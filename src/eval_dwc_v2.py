"""Paired Tier 1 accuracy and matched-query Tier 2 control for DWC-v2.1."""

import argparse
from contextlib import closing, nullcontext
from dataclasses import dataclass
import json
import math
from pathlib import Path
from types import SimpleNamespace
import time

import torch

if __package__:
    from . import dwc_controller as v1
    from .dwc_v2_controller import (ANCHORS, DEFAULT_KL_PENALTY, POSE_BATCH, DecisionBatch, DecisionOracle, DecentralizedController,
                                    LinearBasis, LocalBasis, NoisePlan, PredictiveContrastBasis, Score, edit_basis,
                                    elitist_es, two_point_spsa, verifier_score)
    from .dwc_v2_data import (HOLDOUT_PER_BANK, MAX_LENGTH, MODELS, OFFICIAL, OFFICIAL_FORMATS, OFFICIAL_SHARDS,
                              TRAIN_PER_BANK, TUNE_PER_BANK, file_digest, json_digest, model_source,
                              official_checksum, official_examples, pad_token, swag_examples, tokenize_anchors)
    from .dwc_v2_training import atomic_write, capture_prompt, load_model, load_training_data, read_checkpoint
else:
    import dwc_controller as v1
    from dwc_v2_controller import (ANCHORS, DEFAULT_KL_PENALTY, POSE_BATCH, DecisionBatch, DecisionOracle, DecentralizedController,
                                   LinearBasis, LocalBasis, NoisePlan, PredictiveContrastBasis, Score, edit_basis,
                                   elitist_es, two_point_spsa, verifier_score)
    from dwc_v2_data import (HOLDOUT_PER_BANK, MAX_LENGTH, MODELS, OFFICIAL, OFFICIAL_FORMATS, OFFICIAL_SHARDS,
                             TRAIN_PER_BANK, TUNE_PER_BANK, file_digest, json_digest, model_source,
                             official_checksum, official_examples, pad_token, swag_examples, tokenize_anchors)
    from dwc_v2_training import atomic_write, capture_prompt, load_model, load_training_data, read_checkpoint


KL_MATCHED_ES_RADIUS = .20
GUIDED_BASELINES = ("elitist_es", "elitist_es_kl_matched", "two_point_spsa")


@dataclass(frozen=True)
class BaselineSettings:
    es_radius: float = .35
    spsa_step: float = .50
    spsa_perturb: float = .20


def write_json(path, data):
    atomic_write(path, lambda stream: stream.write(json.dumps(data, indent=2, allow_nan=False).encode() + b"\n"))


def paired_ci(a, b, strata=None):
    diff = torch.tensor(a, dtype=torch.float64) - torch.tensor(b, dtype=torch.float64)
    rng = torch.Generator(device="cpu").manual_seed(12345)
    strata = [len(diff)] if strata is None else strata
    sums = torch.zeros(2000, dtype=torch.float64)
    for block in diff.split(strata):
        idx = torch.randint(len(block), (len(sums), len(block)), generator=rng)
        sums += block[idx].sum(1)
    lo, hi = torch.quantile(sums / len(diff), torch.tensor([.025, .975], dtype=sums.dtype)).tolist()
    return [diff.mean().item(), lo, hi]


def record_score(score, clean, row):
    gold = row.gold
    start, end = clean.correct(gold), score.correct(gold)
    return torch.stack((end.float().mean(), ((~start) & end).float().mean(),
                        (start & (~end)).float().mean(), score.nll[:, gold].mean(),
                        (clean.nll[:, gold] - score.nll[:, gold]).mean(), score.margin(gold).mean(),
                        (score.margin(gold) - clean.margin(gold)).mean(), score.kl.mean())).tolist()


METRICS = ("accuracy", "flip_rate", "regression_rate", "gold_nll", "gold_nll_drop", "margin", "margin_gain", "anchor_kl")


def summarize(rows, comparisons, strata=None):
    scores = {}
    for arm, items in rows.items():
        score = dict(zip(METRICS, torch.tensor([r["scores"] for r in items], dtype=torch.float64).mean(0).tolist()))
        scores[arm] = score
    ci = {}
    for better, reference in comparisons:
        a, b = rows[better], rows[reference]
        if [item["id"] for item in a] != [item["id"] for item in b]:
            raise ValueError("Paired methods must score the same ordered items")
        ci[f"{better}_vs_{reference}"] = {metric: paired_ci([x["scores"][METRICS.index(metric)] for x in a],
                                                            [x["scores"][METRICS.index(metric)] for x in b], strata)
                                            for metric in ("accuracy", "flip_rate", "margin_gain")}
    return {"items": len(next(iter(rows.values()))), "results": scores, "paired_ci95": ci, "per_item": rows}


@torch.no_grad()
def legacy_rollout(oracle, legacy_capture, theta, ablation, noise):
    if ablation == "no-rollback":
        raise ValueError("The matched DWC-v1 reference requires incumbent rollback")
    trials, modules, rank = noise[0].shape
    zero = theta.new_zeros(trials)
    # The historical policy minimizes a scalar, so reverse the shared verifier's sign.
    proxy = SimpleNamespace(score=lambda _gold, _cut, _axes, pose: -oracle(pose.reshape(trials, modules, rank)),
                            anchor_kl=lambda _axes, _pose: zero)
    example = SimpleNamespace(gold=None, cut=None)
    result = v1.guided(proxy, example, legacy_capture, zero, theta.expand(trials, -1),
                       noise[1:].reshape(len(noise) - 1, trials, modules * rank), ablation=ablation)
    return result.best_w.reshape(trials, modules, rank), -result.best_nll


def assert_legacy_order(legacy, reference):
    modules = tuple(legacy.model.model.get_submodule(name) for name in legacy.names)
    if modules != tuple(axis.module for axis in reference.axes):
        raise ValueError("Legacy and predictive projection order differs")
    return modules


def native_legacy_basis(legacy, captured, reference):
    modules = assert_legacy_order(legacy, reference)
    axes = tuple(LinearBasis(m, u_t.T, scaled_v, scaled_v.new_ones(scaled_v.shape[1]))
                 for m, (scaled_v, u_t) in zip(modules, captured.directions))
    return LocalBasis(axes, captured.static)


def query_budget(batch, trials, budget):
    return {"queries_per_trial": budget, "scored_poses": budget * trials,
            "backbone_forwards": budget * math.ceil(trials / batch.pose_batch),
            "backbone_rows": budget * trials * batch.rows}


@torch.no_grad()
def guided_run(batch, baseline, anchor_logp, editor, noise, budgets, method, *, kl_penalty):
    oracle = DecisionOracle(batch, editor, baseline, anchor_logp, kl_penalty=kl_penalty)
    before, before_rows = batch.forwards, batch.forward_rows
    method(oracle)
    total = budgets[-1]
    trials = noise.perturbations.shape[1]
    ledger = query_budget(batch, trials, total)
    if (len(oracle.history) != total or batch.forwards - before != ledger["backbone_forwards"]
            or batch.forward_rows - before_rows != ledger["backbone_rows"]):
        raise RuntimeError("Backbone forwards did not match the declared feedback budget")
    return {b: oracle.selected(b) for b in budgets}


def geometry(ablation):
    return ablation if ablation in ("gain-only", "no-predictive-sensors") else "none"


class Evaluation:
    def __init__(self, model, tokenizer, checkpoints, legacy_checkpoints, tuning, args):
        self.model, self.tokenizer = model, tokenizer
        self.checkpoints, self.legacy_checkpoints = checkpoints, legacy_checkpoints
        self.tuning, self.args = tuning, args
        self.device = model.lm_head.weight.device
        modes = {geometry(controller.ablation) for controller, _ in checkpoints.values()} | {"none"}
        self.providers = {mode: PredictiveContrastBasis(model, mode) for mode in sorted(modes)}
        self.anchors = tokenize_anchors(tokenizer, ANCHORS)
        self.padding = pad_token(tokenizer)
        self.legacy = v1.IntrinsicBody(model) if legacy_checkpoints else None

    def close(self):
        if self.legacy is not None:
            self.legacy.close()

    def _capture(self, row):
        def capture(mode):
            return capture_prompt(self.model, self.providers[mode], row)

        legacy = None
        if self.legacy is not None:
            legacy, full = self.legacy.capture_with(lambda: capture("none"))
            assert_legacy_order(self.legacy, full)
        else:
            full = capture("none")
        captures = {"none": full}
        captures.update({mode: capture(mode) for mode in self.providers if mode != "none"})
        return captures, legacy

    @torch.no_grad()
    def evaluate(self, benchmark, entries, *, tier1, guided_items):
        b0_names = ("clean", *self.checkpoints, *self.legacy_checkpoints)
        b0 = {k: [] for k in b0_names} if tier1 else {}
        baselines = () if getattr(self.args, "skip_baselines", False) else GUIDED_BASELINES
        guided_names = (*self.checkpoints, *self.legacy_checkpoints, *baselines)
        guided = {b: {k: [] for k in guided_names} for b in self.args.budgets}
        ledger = {k: {"scored_poses": 0, "backbone_forwards": 0, "backbone_rows": 0} for k in guided_names}
        prompt_forwards = boundary_changes = guided_count = clean_forwards = b0_forwards = 0
        started = time.monotonic()
        for row, boundary_changed in entries:
            if not tier1 and guided_count == guided_items:
                break
            needs_basis = tier1 or benchmark == "swag20"
            if needs_basis:
                captures, legacy_capture = self._capture(row)
            batch = DecisionBatch(self.model, row, self.anchors, self.padding, self.args.pose_batch)
            clean, anchor_logp = batch.clean()
            clean_forwards += batch.forwards
            boundary_changes += int(boundary_changed)
            needs_guided = guided_count < guided_items and (benchmark == "swag20" or not clean.correct(row.gold).item())
            if not tier1 and not needs_guided:
                continue
            if not needs_basis:
                captures, legacy_capture = self._capture(row)
            prompt_forwards += len(captures)
            if tier1:
                b0["clean"].append({"id": row.id, "scores": record_score(clean, clean, row)})
                before = batch.forwards
                self._tier1(row, batch, clean, anchor_logp, b0, captures, legacy_capture)
                b0_forwards += batch.forwards - before
            if needs_guided:
                self._tier2(row, batch, clean, anchor_logp, guided, ledger, captures, legacy_capture)
                guided_count += 1

        if guided_count != guided_items:
            raise ValueError(f"{benchmark} supplied {guided_count} of {guided_items} requested Tier 2 items")
        result = {"elapsed_sec": round(time.monotonic() - started, 2), "boundary_changes": boundary_changes,
                  "prompt_forwards": prompt_forwards, "clean_forwards": clean_forwards, "b0_forwards": b0_forwards}
        full_arms = tuple(k for k, (ctrl, _) in self.checkpoints.items() if ctrl.ablation == "none")
        ablation_arms = tuple(k for k, (ctrl, _) in self.checkpoints.items() if ctrl.ablation != "none")
        ablation_pairs = [(f, a) for f in full_arms for a in ablation_arms]
        if tier1:
            comparisons = [(name, "clean") for name in b0_names if name != "clean"]
            comparisons.extend((name, ref) for name in self.checkpoints for ref in self.legacy_checkpoints)
            comparisons.extend(ablation_pairs)
            result["tier1"] = summarize(b0, comparisons)
        if guided_count:
            references = (*self.legacy_checkpoints, *baselines)
            pairs = [(name, ref) for name in self.checkpoints for ref in references]
            pairs.extend(ablation_pairs)
            result["tier2"] = {b: summarize(items, pairs) for b, items in guided.items()}
            result["tier2_ledger_at_max_budget"] = ledger
        return result

    def _tier1(self, row, batch, clean, anchor, out, captures, legacy_capture):
        for mode, basis in captures.items():
            chosen = [(name, controller.reflex(basis.features, theta))
                      for name, (controller, theta) in self.checkpoints.items() if geometry(controller.ablation) == mode]
            self._record_poses(chosen, basis, row, batch, clean, anchor, out)
        if legacy_capture is not None:
            basis = native_legacy_basis(self.legacy, legacy_capture, captures["none"])
            chosen = [(name, v1.reflex(legacy_capture, v1.unpack(theta), ablation)[0].reshape(1, -1, 3))
                      for name, (theta, ablation) in self.legacy_checkpoints.items()]
            self._record_poses(chosen, basis, row, batch, clean, anchor, out)

    @staticmethod
    def _record_poses(chosen, basis, row, batch, clean, anchor, out):
        if chosen:
            with edit_basis(basis) as editor:
                score = batch.measure(editor, torch.cat([pose for _, pose in chosen]), anchor)
            for (name, _), nll, kl in zip(chosen, score.nll.split(1), score.kl.split(1)):
                out[name].append({"id": row.id, "scores": record_score(Score(nll, kl), clean, row)})

    def _tier2(self, row, batch, clean, anchor, out, ledger, captures, legacy_capture):
        args, tune = self.args, self.tuning
        rng = torch.Generator(device=self.device).manual_seed(int(json_digest((args.seed, row.id))[:16], 16))
        noise = NoisePlan.draw(args.budgets[-1], args.trials, captures["none"].features.shape[:2], rng)
        for mode, basis in captures.items():
            methods = {k: (lambda feedback, ctrl=ctrl, theta=theta: ctrl.rollout(
                           basis.features, theta.expand(args.trials, -1), noise, feedback))
                       for k, (ctrl, theta) in self.checkpoints.items() if geometry(ctrl.ablation) == mode}
            if mode == "none":
                if not getattr(args, "skip_baselines", False):
                    methods["elitist_es"] = lambda f: elitist_es(f, noise.perturbations, tune.es_radius)
                    methods["elitist_es_kl_matched"] = lambda f: elitist_es(f, noise.perturbations, KL_MATCHED_ES_RADIUS)
                    methods["two_point_spsa"] = lambda f: two_point_spsa(f, noise.perturbations, tune.spsa_step, tune.spsa_perturb)
                methods.update({k: (lambda f, theta=theta, ab=ab: legacy_rollout(f, legacy_capture, theta, ab,
                                                                              noise.perturbations))
                                for k, (theta, ab) in self.legacy_checkpoints.items()})
            with edit_basis(basis) as editor:
                for name, run in methods.items():
                    scores = guided_run(batch, clean, anchor, editor, noise, args.budgets, run, kl_penalty=args.kl_penalty)
                    for b, score in scores.items():
                        out[b][name].append({"id": row.id, "scores": record_score(score, clean, row)})
                    for key, value in query_budget(batch, args.trials, args.budgets[-1]).items():
                        if key in ledger[name]:
                            ledger[name][key] += value


@torch.no_grad()
def tune_baselines(model, rows, anchors, padding, args):
    provider = PredictiveContrastBasis(model)
    es = [(x,) for x in (.10, KL_MATCHED_ES_RADIUS, .35, .50)]
    spsa = [(step, radius) for step in (.25, .50) for radius in (.10, .20)]
    grid_metrics = ("verifier_score", "flip_rate", "margin_gain", "anchor_kl")
    totals = {cfg: torch.zeros(len(grid_metrics), dtype=torch.float64) for cfg in (*es, *spsa)}
    for row in rows:
        batch = DecisionBatch(model, row, anchors, padding, args.pose_batch)
        device = batch.device
        basis = capture_prompt(model, provider, row)
        baseline, anchor = batch.clean()
        rng = torch.Generator(device=device).manual_seed(int(json_digest((args.seed, row.id))[:16], 16))
        noise = NoisePlan.draw(args.budgets[-1], args.trials, basis.features.shape[:2], rng)
        with edit_basis(basis) as editor:
            for cfg in totals:
                method = elitist_es if len(cfg) == 1 else two_point_spsa
                scores = guided_run(batch, baseline, anchor, editor, noise, args.budgets,
                                    lambda f: method(f, noise.perturbations, *cfg), kl_penalty=args.kl_penalty)
                for score in scores.values():
                    metrics = dict(zip(METRICS, record_score(score, baseline, row)))
                    value = verifier_score(score, baseline, row.gold, args.kl_penalty).mean().item()
                    totals[cfg] += totals[cfg].new_tensor([value, *(metrics[key] for key in grid_metrics[1:])])
    best_es = max(es, key=lambda cfg: totals[cfg][:2].tolist())
    best_spsa = max(spsa, key=lambda cfg: totals[cfg][:2].tolist())
    denom = len(rows) * len(args.budgets)
    return {"es_radius": best_es[0], "spsa_step": best_spsa[0], "spsa_perturb": best_spsa[1], "items": len(rows),
            "ids_sha256": json_digest([r.id for r in rows]), "budgets": list(args.budgets), "trials": args.trials,
            "kl_penalty": args.kl_penalty,
            "grid_scores": [dict(settings=cfg, **dict(zip(grid_metrics, (vals / denom).tolist())))
                            for cfg, vals in totals.items()]}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-smoke-test", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--model", choices=MODELS, default="minicpm5_1b")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--checkpoint", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--legacy-checkpoint", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--out-json", type=Path)
    tiers = parser.add_mutually_exclusive_group()
    tiers.add_argument("--tier1-only", action="store_true")
    tiers.add_argument("--tier2-only", action="store_true")
    parser.add_argument("--benchmarks", nargs="+", choices=OFFICIAL, default=list(OFFICIAL))
    parser.add_argument("--prompt-format", choices=OFFICIAL_FORMATS, default="mc_letter")
    parser.add_argument("--kl-penalty", type=float, default=DEFAULT_KL_PENALTY,
                        help="Tier 2 verifier's anchor KL coefficient. Use 0.0 for margin-only feedback.")
    parser.add_argument("--tier2-items", type=int, default=100)
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--budgets", nargs="+", type=int, default=[10, 20])
    parser.add_argument("--pose-batch", type=int, default=POSE_BATCH)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--tuning-json", type=Path)
    parser.add_argument("--tune-output", type=Path)
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--bank-dir", type=Path)
    parser.add_argument("--train-per-bank", type=int, default=TRAIN_PER_BANK)
    parser.add_argument("--holdout-per-bank", type=int, default=HOLDOUT_PER_BANK)
    parser.add_argument("--tune-per-bank", type=int, default=TUNE_PER_BANK)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    args = parser.parse_args(argv)
    args.budgets = tuple(sorted(set(args.budgets)))
    if args.trials < 1 or args.pose_batch < 1 or args.tier2_items < 0 or any(b < 2 or b % 2 for b in args.budgets):
        parser.error("Expected positive trials and pose batch, nonnegative cohort size and positive even budgets")
    if not math.isfinite(args.kl_penalty) or args.kl_penalty < 0:
        parser.error("--kl-penalty must be finite and nonnegative")
    if len(set(args.benchmarks)) != len(args.benchmarks):
        parser.error("Each benchmark may be specified once")
    if not args.cpu_smoke_test:
        if args.tune_output:
            if args.model != "minicpm5_1b" or args.bank_dir is None:
                parser.error("Tune once on the MiniCPM5-1B contrastive tuning partition")
        elif not args.checkpoint or args.out_json is None:
            parser.error("Specify --checkpoint NAME=PATH and --out-json for evaluation")
    return args


def checkpoints(args, device):
    current, legacy, metadata = {}, {}, {}
    for specs, old in ((args.checkpoint, False), (args.legacy_checkpoint, True)):
        for spec in specs:
            name, sep, path = spec.partition("=")
            if not sep or not name or not path or name in (*metadata, "clean", *GUIDED_BASELINES):
                raise ValueError(f"Expected a unique NAME=PATH checkpoint: {spec}")
            data = torch.load(path, map_location="cpu", weights_only=True) if old else read_checkpoint(Path(path))
            ablation = data.get("ablation", "none")
            if old:
                legacy[name] = (data["theta"].reshape(v1.NUM_PARAMS).float().to(device), ablation)
            else:
                policy = DecentralizedController(
                    active_fraction=data["settings"]["controller"]["active_fraction"], ablation=ablation,
                )
                current[name] = (policy, data["theta"].to(device))
            metadata[name] = {"file": Path(path).name, "sha256": file_digest(Path(path)),
                              "generation": data["generation"], "ablation": ablation,
                              "basis_B0": "legacy" if old else geometry(ablation),
                              "basis_guided": "none" if old else geometry(ablation)}
            if not old:
                metadata[name]["data_sha256"] = data["settings"]["data_sha256"]
    return current, legacy, metadata


def pooled_results(results, current, legacy, budgets):
    full_arms = tuple(k for k, (ctrl, _) in current.items() if ctrl.ablation == "none")
    ablation_arms = tuple(k for k, (ctrl, _) in current.items() if ctrl.ablation != "none")
    ablation_pairs = [(f, a) for f in full_arms for a in ablation_arms]
    datasets = [r["tier1"] for r in results.values() if "tier1" in r]
    references = ("clean", *legacy)
    pairs = [(k, ref) for k in current for ref in references] + ablation_pairs
    result = {}
    if datasets:
        strata = [d["items"] for d in datasets]
        pooled = {k: [e for d in datasets for e in d["per_item"][k]] for k in datasets[0]["per_item"]}
        result["tier1_micro"] = summarize(pooled, pairs, strata)
        result["tier1_micro"].pop("per_item")
        result["tier1_macro_accuracy"] = {k: sum(d["results"][k]["accuracy"] for d in datasets) / len(datasets) for k in pooled}
    guided = [r["tier2"] for k, r in results.items() if "tier2" in r and k != "swag20"]
    if guided:
        present = set(guided[0][budgets[0]]["per_item"])
        references = tuple(ref for ref in (*legacy, *GUIDED_BASELINES) if ref in present)
        pairs = [(k, ref) for k in current for ref in references] + ablation_pairs
        result["tier2_official"] = {}
        for b in budgets:
            strata = [d[b]["items"] for d in guided]
            pooled = {k: [e for d in guided for e in d[b]["per_item"][k]] for k in guided[0][b]["per_item"]}
            result["tier2_official"][b] = summarize(pooled, pairs, strata)
            result["tier2_official"][b].pop("per_item")
    return result


def main(argv=None):
    args = parse_args(argv)
    if args.cpu_smoke_test:
        if __package__:
            from .dwc_v2_smoke import cpu_smoke_test
            from .dwc_v2_controller import parse_args as training_args
        else:
            from dwc_v2_smoke import cpu_smoke_test
            from dwc_v2_controller import parse_args as training_args
        tests = training_args(["--cpu-smoke-test"])
        tests.bank_dir, tests.model_dir = args.bank_dir, args.model_dir
        return cpu_smoke_test(tests)

    from transformers import AutoTokenizer

    target = args.tune_output if args.tune_output else args.out_json
    if target.exists():
        raise FileExistsError(f"Choose a new output file: {target}")
    device = torch.device(args.device)
    if args.tune_output:
        source, tokenizer, banks = load_training_data(args)
        report = tune_baselines(load_model(source, device), banks.rows("tune"), tokenize_anchors(tokenizer, ANCHORS),
                                pad_token(tokenizer), args)
        report["data_sha256"] = banks.fingerprint
        write_json(target, report)
        return

    source = model_source(args.model, args.model_dir)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    current, legacy, metadata = checkpoints(args, device)
    raw_tuning = json.loads(args.tuning_json.read_bytes()) if args.tuning_json else {}
    if args.tuning_json and raw_tuning.get("kl_penalty") != args.kl_penalty:
        raise ValueError("Evaluation and baseline tuning must use the same --kl-penalty")
    if raw_tuning and raw_tuning["budgets"] != list(args.budgets):
        raise ValueError("Evaluation and baseline tuning must use the same feedback budgets")
    if raw_tuning and any(metadata[name]["data_sha256"] != raw_tuning["data_sha256"] for name in current):
        raise ValueError("The tuning split must come from the checkpoint's data partition")
    tuning = BaselineSettings(**{k: raw_tuning[k] for k in BaselineSettings.__annotations__ if k in raw_tuning})
    results = {}
    report = {"model": MODELS[args.model], "config_sha256": file_digest(source / "config.json"),
              "tokenizer_sha256": file_digest(source / "tokenizer.json"),
              "checkpoints": metadata, "pairs": results, "metrics_order": METRICS,
              "trials": args.trials, "budgets": args.budgets, "seed": args.seed, "tuning": raw_tuning or vars(tuning),
              "prompt_format": args.prompt_format, "kl_penalty": args.kl_penalty,
              "feedback": "gold margin gain - kl_penalty * anchor KL" if args.kl_penalty else "gold margin gain",
              "elitist_es_kl_matched_radius": KL_MATCHED_ES_RADIUS, "cohort_size_per_official_task": args.tier2_items}
    with closing(Evaluation(load_model(source, device), tokenizer, current, legacy, tuning, args)) as suite:
        for benchmark in args.benchmarks:
            print(f"Evaluating {benchmark}", flush=True)
            entries = official_examples(tokenizer, benchmark, format=args.prompt_format)
            result = suite.evaluate(benchmark, entries, tier1=not args.tier2_only,
                                    guided_items=0 if args.tier1_only else args.tier2_items)
            results[benchmark] = {"prompt_format": args.prompt_format,
                                  "dataset_revision": OFFICIAL_SHARDS[benchmark][1],
                                  "records_sha256": official_checksum(benchmark, args.prompt_format), **result}
            write_json(target, report)
        if not args.tier1_only:
            print("Evaluating pinned SWAG 20", flush=True)
            results["swag20"] = {"prompt_format": "continuation", **suite.evaluate(
                "swag20", ((row, False) for row in swag_examples(tokenizer)), tier1=False, guided_items=20,
            )}
    report["pooled"] = pooled_results(results, current, legacy, args.budgets)
    write_json(target, report)


if __name__ == "__main__":
    main()

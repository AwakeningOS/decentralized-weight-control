"""Matched-query DWC-v2.1 revision experiments on frozen text decoders."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from functools import partial
from itertools import product
import json
import math
from pathlib import Path

import torch

from .dwc_v2_architectures import UniversalContrastBasis
from .dwc_v2_controller import (
    ACTIVE_FRACTION, ANCHORS, DEFAULT_KL_PENALTY, LIMIT, POSE_BATCH, RANK,
    DecisionBatch, DecentralizedController, LocalBasis, NoisePlan, PredictiveContrastBasis,
    edit_basis, elitist_es, orthogonal_axes, two_point_spsa, verifier_score,
)
from .dwc_v2_data import (
    BANKS, HOLDOUT_PER_BANK, MAX_LENGTH, MODELS, OFFICIAL, OFFICIAL_FORMATS, OFFICIAL_SHARDS,
    TRAIN_PER_BANK, TUNE_PER_BANK, file_digest, json_digest, model_source, official_checksum,
    official_examples, pad_token, tokenize_anchors, words,
)
from .dwc_v2_training import SCHEMA, capture_prompt, load_model, load_training_data, output_lock, read_checkpoint
from .eval_dwc_v2 import METRICS, guided_run, paired_ci, query_budget, record_score, write_json
from .eval_dwc_v2_transfer import TRANSFER_MODELS, load_assets, load_model as load_transfer_model


UNSEEN_ANCHOR_DOMAINS = {
    "science": (
        "A spectrometer separates light into wavelengths that identify atoms in a sample.",
        "Seasonal changes in daylight influence the timing of migration in many birds.",
        "Deep ocean currents transport dissolved oxygen and heat between distant basins.",
        "A catalyst changes the reaction rate by providing a pathway with lower activation energy.",
    ),
    "mathematics": (
        "Every finite tree with at least two vertices has at least two leaves.",
        "The integral of an odd function over a symmetric interval is zero.",
        "Similar triangles have equal angles and proportional lengths on corresponding sides.",
        "The product of two orthogonal matrices remains orthogonal in the same dimension.",
    ),
    "narrative": (
        "The librarian sorted the returned books before opening the reading room for visitors.",
        "A courier left the parcel beside the blue door and continued along the narrow street.",
        "The hikers counted their supplies before deciding where to spend the evening.",
        "At the community garden, neighbors traded seedlings and compared notes about the soil.",
    ),
    "python": (
        "def leading_values(records):\n    return [record[0] for record in records if record]",
        "from collections import Counter\n\nfrequencies = Counter(word.casefold() for word in document.split())",
        "def shared_keys(first, second):\n    return sorted(first.keys() & second.keys())",
        "def cumulative_sum(values):\n    total = 0\n    for value in values:\n        total += value\n        yield total",
    ),
    "exposition": (
        "An index provides readers with alphabetical access to subjects discussed throughout a book.",
        "Public transit schedules often change when a city expands weekend service.",
        "A committee can compare two proposals by evaluating both against the same criteria.",
        "Practice sessions help a choir coordinate its timing before the first public performance.",
    ),
}
UNSEEN_ANCHORS = tuple(text for group in UNSEEN_ANCHOR_DOMAINS.values() for text in group)
UNSEEN_POSITIONS = 8
REVISION_METRICS = (*METRICS, "unseen_anchor_kl", "mean_step_l2", "mean_active_modules", "best_pose_l2")
TUNING_METRICS = ("verifier_score", "flip_rate", "margin_gain", "anchor_kl")
RADIUS_GRID = (.20, .35, .50, .75)
GRIDS = {
    "elitist_es": (("es_radius",), tuple((r,) for r in (.10, .20, .35, .50, .75, 1., 1.25))),
    "two_point_spsa": (("spsa_step", "spsa_perturb"), tuple(product((.25, .50, .75), (.10, .20, .35)))),
    "sparse_es": (("sparse_es_radius",), tuple((r,) for r in RADIUS_GRID)),
    "sparse_es_credit": (("sparse_credit_radius", "sparse_credit_gain"), tuple(product(RADIUS_GRID, (.25, .50, .75, 1.)))),
    "guided_es": (("guided_es_radius",), tuple((r,) for r in (.15, .25, .35, .50, .75))),
}
TARGET_METHODS = {
    "target_tuned_es": "elitist_es",
    "target_tuned_spsa": "two_point_spsa",
    "target_tuned_sparse_es_credit": "sparse_es_credit",
}
SOURCE_TUNING_KIND = "dwc_v2_revision_source_tuning_v1"


@dataclass(frozen=True)
class BaselineSettings:
    es_radius: float = .35
    spsa_step: float = .50
    spsa_perturb: float = .20
    sparse_es_radius: float = .35
    sparse_credit_radius: float = .35
    sparse_credit_gain: float = .50
    guided_es_radius: float = .35


def active_mask(priority):
    modules = priority.shape[1]
    count = max(1, min(modules, round(ACTIVE_FRACTION * modules)))
    indices = priority.topk(count, dim=1).indices
    return torch.zeros_like(priority).scatter_(1, indices, 1.)[..., None]


@torch.no_grad()
def sparse_es(feedback, noise, radius, credit_gain=0.):
    """Sparse elitist search with optional directional credit."""
    best = torch.zeros_like(noise.perturbations[0])
    trace = torch.zeros_like(best)
    score = best.new_zeros(len(best))
    for i, (eps, gumbel) in enumerate(zip(noise.perturbations, noise.gates, strict=True)):
        priority, delta = gumbel, radius * eps
        if i and credit_gain:
            priority = .75 * trace.abs().amax(-1) + .25 * gumbel
            delta = delta + credit_gain * trace
        proposal = (best + active_mask(priority) * delta).clamp(-LIMIT, LIMIT)
        observed = feedback(proposal)
        gain = observed - score
        if credit_gain:
            trace = .8 * trace + .2 * (proposal - best) * (gain[:, None, None] / .2).tanh()
        best = torch.where((gain > 0.)[:, None, None], proposal, best)
        score = torch.maximum(score, observed)
    return best, score


def history_axes(directions):
    # Rank-deficient history must stay in its measured span. The shared
    # orthogonalization routine completes dependent columns if given any.
    axes = directions[:, :0]
    for direction in directions.unbind(1):
        amplitude = direction.abs().amax()
        if amplitude == 0.:
            continue
        column = direction / amplitude
        residual = column - axes @ (axes.T @ column)
        if residual.norm() > 1e-5 * column.norm():
            axes = orthogonal_axes(torch.cat((axes, column[:, None]), dim=1))
    return axes


def guided_direction(eps, axes):
    rank = axes.shape[1]
    if rank == 0:
        return eps
    # Apply the square root of .5 I + .5 (D/r) QQ^T to a NoisePlan draw.
    # The projected and orthogonal components of an isotropic draw are independent.
    along = axes @ (axes.T @ eps)
    return math.sqrt(.5) * (eps - along) + math.sqrt(.5 + .5 * eps.numel() / rank) * along


@torch.no_grad()
def guided_es(feedback, noise, radius):
    """Use the Guided ES covariance with a four-step signed feedback history."""
    best = torch.zeros_like(noise.perturbations[0])
    score = best.new_zeros(len(best))
    history = []
    for eps in noise.perturbations:
        if history:
            columns = torch.stack(history, dim=-1)
            eps = torch.stack([guided_direction(e, history_axes(h)) for e, h in
                               zip(eps.flatten(1), columns, strict=True)]).reshape_as(best)
        proposal = (best + radius * eps).clamp(-LIMIT, LIMIT)
        observed = feedback(proposal)
        gain = observed - score
        history = [*history[-3:], (proposal - best).flatten(1) * (gain[:, None] / .2).tanh()]
        best = torch.where((gain > 0.)[:, None, None], proposal, best)
        score = torch.maximum(score, observed)
    return best, score


def baseline_methods(noise, settings):
    return {
        "elitist_es": partial(elitist_es, noise=noise.perturbations, radius=settings.es_radius),
        "two_point_spsa": partial(two_point_spsa, noise=noise.perturbations,
                                  step=settings.spsa_step, perturb=settings.spsa_perturb),
        "sparse_es": partial(sparse_es, noise=noise, radius=settings.sparse_es_radius),
        "sparse_es_credit": partial(sparse_es, noise=noise, radius=settings.sparse_credit_radius,
                                    credit_gain=settings.sparse_credit_gain),
        "guided_es": partial(guided_es, noise=noise, radius=settings.guided_es_radius),
    }


def zero_state_outputs(features, theta):
    controller = DecentralizedController
    inputs = features.unsqueeze(0)
    dynamic = features.new_zeros(*inputs.shape[:-1], controller.DYNAMIC)
    return torch.stack(controller._policy(inputs, dynamic, controller.unpack(theta)), dim=-1)


def fixed_scalar_theta(outputs, reference):
    values = torch.as_tensor(outputs, dtype=reference.dtype, device=reference.device)
    if values.shape != (DecentralizedController.OUTPUT,) or not values.isfinite().all():
        raise ValueError("Expected five finite raw controller outputs")
    theta = torch.zeros_like(reference)
    DecentralizedController.unpack(theta)[-1].copy_(values)
    return theta


class ProposalTrace:
    """Record proposals against the best previously evaluated pose in each trial."""

    def __init__(self, zero, budgets):
        self.best = zero
        self.fitness = zero.new_zeros(len(zero))
        self.budgets = budgets
        self.steps, self.active, self.selected = [], [], {}

    def observe(self, feedback, pose):
        delta = pose - self.best
        self.steps.append(delta.flatten(1).norm(dim=1))
        self.active.append(delta.ne(0.).any(dim=-1).sum(dim=-1))
        observed = feedback(pose)
        self.best = torch.where((observed > self.fitness)[:, None, None], pose, self.best)
        self.fitness = torch.maximum(self.fitness, observed)
        if len(self.steps) in self.budgets:
            self.selected[len(self.steps)] = self.best
        return observed

    def metrics(self, budget):
        return {
            "mean_step_l2": torch.stack(self.steps[:budget]).mean().item(),
            "mean_active_modules": torch.stack(self.active[1:budget]).float().mean().item(),
            "best_pose_l2": self.selected[budget].flatten(1).norm(dim=1).mean().item(),
        }


def decision_rollout(batch, clean, anchor_logp, editor, noise, budgets, run, kl_penalty):
    trace = ProposalTrace(torch.zeros_like(noise.perturbations[0]), budgets)
    scores = guided_run(batch, clean, anchor_logp, editor, noise, budgets,
                        lambda oracle: run(partial(trace.observe, oracle)), kl_penalty=kl_penalty)
    return scores, trace


class AnchorKL:
    """Independent next-token KL measurement at the last n positions of each anchor."""

    @torch.no_grad()
    def __init__(self, model, anchors, pad_id, *, positions=1, pose_batch=1):
        if positions < 1 or pose_batch < 1 or not anchors or min(map(len, anchors)) < positions:
            raise ValueError("Every anchor must have enough tokens for the requested positions")
        self.model, self.pose_batch = model, pose_batch
        self.rows = len(anchors)
        self.positions = self.rows * positions
        self.forwards = 0
        device = model.lm_head.weight.device
        width = max(map(len, anchors))
        self.ids = torch.tensor([list(a) + [pad_id] * (width - len(a)) for a in anchors], device=device)
        self.row_indices = torch.arange(self.rows, device=device)[:, None]
        self.token_indices = torch.tensor([range(len(a) - positions, len(a)) for a in anchors], device=device)
        self.clean = tuple((logp, logp.exp()) for logp in self._log_probs(self._tail(self.ids, 1)))

    def _tail(self, ids, count):
        self.forwards += 1
        hidden = self.model.model(input_ids=ids, use_cache=False).last_hidden_state
        tail = hidden.reshape(count, *self.ids.shape, -1)[:, self.row_indices, self.token_indices]
        return tail.flatten(1, 2)

    def _log_probs(self, tail):
        for positions in tail.split(16, dim=1):
            yield self.model.lm_head(positions).float().log_softmax(-1)

    @torch.no_grad()
    def measure(self, editor, poses):
        result = poses.new_zeros(len(poses), dtype=torch.float32)
        nonzero = poses.ne(0.).flatten(1).any(1).nonzero(as_tuple=True)[0]
        previous = editor.coefficients
        try:
            for indices in nonzero.split(self.pose_batch):
                if not len(indices):
                    continue
                chunk = poses[indices].to(self.model.lm_head.weight.dtype)
                editor.coefficients = chunk.repeat_interleave(self.rows, dim=0)
                tail = self._tail(self.ids.repeat(len(chunk), 1), len(chunk))
                total = result.new_zeros(len(chunk))
                for (clean, p), posed in zip(self.clean, self._log_probs(tail), strict=True):
                    total += (p * (clean - posed)).sum(dim=(-1, -2))
                result[indices] = (total / self.positions).clamp_min(0.)
        finally:
            editor.coefficients = previous
        return result


def unseen_probe(model, tokenizer, padding, pose_batch):
    signatures = {words(anchor) for anchor in UNSEEN_ANCHORS}
    if len(signatures) != 20 or signatures.intersection(map(words, ANCHORS)):
        raise ValueError("Expected twenty distinct held-out anchors disjoint from training anchors")
    return AnchorKL(model, tokenize_anchors(tokenizer, UNSEEN_ANCHORS), padding,
                    positions=UNSEEN_POSITIONS, pose_batch=pose_batch)


def evenly_spaced_layers(total, count):
    if not 1 <= count <= total:
        raise ValueError(f"Expected a layer count between 1 and {total}, received {count}")
    if count == 1:
        return (total // 2,)
    return tuple(round(i * (total - 1) / (count - 1)) for i in range(count))


def restrict_search(basis, noise, modules):
    indices = [i for i, axis in enumerate(basis.axes) if axis.module in modules]
    if not indices:
        raise ValueError("The selected layers have no basis modules")
    if len(indices) == len(basis.axes):
        return basis, noise
    index = torch.tensor(indices, device=basis.features.device)
    local = LocalBasis(tuple(basis.axes[i] for i in indices), basis.features.index_select(0, index))
    return local, NoisePlan(noise.perturbations.index_select(2, index), noise.gates.index_select(2, index))


@torch.no_grad()
def select_cohorts(model, entries, anchors, padding, pose_batch, tier2_items, target_items):
    """Classify in pinned dataset order, then partition by clean-error ordinal."""
    evaluation, tuning, clean_forwards = {}, {}, {}
    seen = set()
    for benchmark, rows in entries.items():
        errors, forwards = [], 0
        for row, _ in rows:
            if row.id in seen:
                raise ValueError(f"Duplicate official item ID {row.id}")
            seen.add(row.id)
            batch = DecisionBatch(model, row, anchors, padding, pose_batch)
            clean, _ = batch.clean()
            forwards += batch.forwards
            if not clean.correct(row.gold).item():
                errors.append(row)
                if len(errors) == tier2_items + target_items:
                    break
        if len(errors) != tier2_items + target_items:
            raise ValueError(f"{benchmark} supplied {len(errors)} of {tier2_items + target_items} required clean errors")
        evaluation[benchmark], tuning[benchmark] = errors[:tier2_items], errors[tier2_items:]
        clean_forwards[benchmark] = forwards
    assert item_ids(evaluation).isdisjoint(item_ids(tuning))
    return evaluation, tuning, clean_forwards


def item_ids(cohorts):
    return {row.id for rows in cohorts.values() for row in rows}


def summarize(rows, *, strata=None, per_item=True):
    arms = tuple(rows)
    ids = [row["id"] for row in rows["dwc_v2_1"]]
    if any([row["id"] for row in rows[arm]] != ids for arm in arms):
        raise ValueError("Paired arms must score the same ordered items")
    values = {arm: {key: [row[key] for row in rows[arm]] for key in REVISION_METRICS} for arm in arms}
    result = {
        "items": len(ids),
        "results": {arm: {key: math.fsum(xs) / len(ids) for key, xs in values[arm].items()} for arm in arms},
        "paired_ci95": {f"dwc_v2_1_vs_{arm}": {
            key: paired_ci(values["dwc_v2_1"][key], values[arm][key], strata) for key in REVISION_METRICS
        } for arm in arms if arm != "dwc_v2_1"},
    }
    if per_item:
        result["per_item"] = rows
    return result


class RevisionEvaluation:
    def __init__(self, model, provider, tokenizer, controller, theta, args):
        self.model, self.provider, self.tokenizer = model, provider, tokenizer
        self.controller, self.theta, self.args = controller, theta, args
        self.anchors, self.padding = tokenize_anchors(tokenizer, ANCHORS), pad_token(tokenizer)
        layer_modules = tuple(set(layer.modules()) for layer in model.model.layers)
        self.layer_groups = {}
        for count in args.layer_counts or (len(layer_modules),):
            layers = evenly_spaced_layers(len(layer_modules), count)
            self.layer_groups[count] = (layers, set().union(*(layer_modules[i] for i in layers)))
        rng = torch.Generator(device=theta.device).manual_seed(42)
        self.initial_theta = controller.initialize(rng)

    def prepare(self, row):
        batch = DecisionBatch(self.model, row, self.anchors, self.padding, self.args.pose_batch)
        clean, anchor = batch.clean()
        basis = capture_prompt(self.model, self.provider, row)
        rng = torch.Generator(device=batch.device).manual_seed(int(json_digest((self.args.seed, row.id))[:16], 16))
        noise = NoisePlan.draw(self.args.budgets[-1], self.args.trials, basis.features.shape[:2], rng)
        return batch, clean, anchor, basis, noise

    def policy_run(self, basis, noise, theta):
        return partial(self.controller.rollout, basis.features, theta.expand(self.args.trials, -1), noise)

    @torch.no_grad()
    def tune(self, rows, count, methods, *, fixed_outputs=None):
        """Select settings on tuning items only, with the same budget prefixes as evaluation."""
        args = self.args
        layers, modules = self.layer_groups[count]
        configs = {arm: [dict(zip(GRIDS[arm][0], cfg, strict=True)) for cfg in GRIDS[arm][1]] for arm in methods}
        totals = {arm: [[0.] * len(TUNING_METRICS) for _ in cfgs] for arm, cfgs in configs.items()}
        output_means, step_means, dimensions = [], [], set()
        for row in rows:
            batch, clean, anchor, basis, noise = self.prepare(row)
            basis, noise = restrict_search(basis, noise, modules)
            dimensions.add(basis.features.shape[0] * RANK)
            if fixed_outputs is None:
                output_means.append(zero_state_outputs(basis.features, self.theta).reshape(-1, 5).mean(0))
            with edit_basis(basis) as editor:
                roll = partial(decision_rollout, batch, clean, anchor, editor, noise, args.budgets,
                               kl_penalty=args.kl_penalty)
                _, trace = roll(self.policy_run(basis, noise, self.theta))
                step_means.extend(trace.metrics(budget)["mean_step_l2"] for budget in args.budgets)
                for arm, cfgs in configs.items():
                    for cfg, sums in zip(cfgs, totals[arm], strict=True):
                        scores, _ = roll(baseline_methods(noise, BaselineSettings(**cfg))[arm])
                        for score in scores.values():
                            fitness = verifier_score(score, clean, row.gold, args.kl_penalty).mean().item()
                            measured = dict(zip(METRICS, record_score(score, clean, row), strict=True))
                            vals = (fitness, *(measured[key] for key in TUNING_METRICS[1:]))
                            for i, value in enumerate(vals):
                                sums[i] += value
        if len(dimensions) != 1:
            raise ValueError("Tuning requires a nonempty cohort with a consistent basis dimension")
        if fixed_outputs is None:
            fixed_outputs = torch.stack(output_means).mean(0).tolist()
        denominator = len(rows) * len(args.budgets)
        settings, grid_scores = {}, {}
        for arm, cfgs in configs.items():
            index = max(range(len(cfgs)), key=lambda i: tuple(totals[arm][i][:2]))
            settings.update(cfgs[index])
            grid_scores[arm] = [
                {"settings": cfg, **dict(zip(TUNING_METRICS, (v / denominator for v in vals), strict=True))}
                for cfg, vals in zip(cfgs, totals[arm], strict=True)
            ]
        ids = [row.id for row in rows]
        return {
            "settings": settings, "grid_scores": grid_scores, "fixed_scalar_outputs": fixed_outputs,
            "dwc_mean_step_l2": math.fsum(step_means) / len(step_means),
            "items": len(ids), "item_ids": ids, "ids_sha256": json_digest(ids),
            "layers": layers, "dof": dimensions.pop(), "budgets": list(args.budgets), "trials": args.trials,
            "kl_penalty": args.kl_penalty, "seed": args.seed,
        }

    @torch.no_grad()
    def evaluate(self, cohorts, source, target):
        args = self.args
        unseen = unseen_probe(self.model, self.tokenizer, self.padding, args.unseen_pose_batch)
        tuning = source["settings"] if source else {}
        summaries = {}
        for count, (layers, modules) in self.layer_groups.items():
            calibration = target.get(count) or source
            fixed = fixed_scalar_theta((source or calibration)["fixed_scalar_outputs"], self.theta)
            target_settings = target.get(count, {}).get("settings", {})
            settings = BaselineSettings(**(tuning or {
                key: value for key, value in target_settings.items() if key in ("sparse_es_radius", "guided_es_radius")
            }))
            dimensions = set()
            results = {}
            for benchmark, rows in cohorts.items():
                outputs = {b: {} for b in args.budgets}
                query_totals = {b: Counter() for b in args.budgets}
                for row in rows:
                    batch, clean, anchor, basis, noise = self.prepare(row)
                    basis, noise = restrict_search(basis, noise, modules)
                    dof = basis.features.shape[0] * RANK
                    dimensions.add(dof)
                    radius = calibration["dwc_mean_step_l2"] / math.sqrt(dof)
                    methods = {
                        "dwc_v2_1": self.policy_run(basis, noise, self.theta),
                        "untrained_dwc": self.policy_run(basis, noise, self.initial_theta),
                        "fixed_scalar_dwc": self.policy_run(basis, noise, fixed),
                        **baseline_methods(noise, settings),
                        "norm_matched_es": partial(elitist_es, noise=noise.perturbations, radius=radius),
                    }
                    if target_settings:
                        allowed = getattr(args, "target_tune_methods", tuple(TARGET_METHODS))
                        baselines = baseline_methods(noise, BaselineSettings(**target_settings))
                        methods.update({alias: baselines[name] for alias, name in TARGET_METHODS.items()
                                        if alias in allowed})
                    for b in args.budgets:
                        ledger = query_budget(batch, args.trials, b)
                        ledger.pop("queries_per_trial")
                        query_totals[b].update(ledger)
                    with edit_basis(basis) as editor:
                        for arm, method in methods.items():
                            scores, trace = decision_rollout(batch, clean, anchor, editor, noise, args.budgets,
                                                             method, args.kl_penalty)
                            poses = torch.cat([trace.selected[b] for b in args.budgets])
                            off_prompt = unseen.measure(editor, poses).reshape(-1, args.trials).mean(1).tolist()
                            for (b, score), kl in zip(scores.items(), off_prompt, strict=True):
                                outputs[b].setdefault(arm, []).append({
                                    "id": row.id,
                                    **dict(zip(METRICS, record_score(score, clean, row), strict=True)),
                                    "unseen_anchor_kl": kl, **trace.metrics(b),
                                })
                results[benchmark] = {b: {**summarize(outputs[b]), "queries_per_arm": {
                    "queries_per_trial": b, **query_totals[b],
                }} for b in args.budgets}
            if len(dimensions) != 1:
                raise ValueError("Evaluation requires a consistent basis dimension")
            pooled = {}
            for b in args.budgets:
                blocks = [result[b] for result in results.values()]
                strata = [block["items"] for block in blocks]
                merged = {arm: [row for block in blocks for row in block["per_item"][arm]]
                          for arm in blocks[0]["per_item"]}
                pooled[b] = summarize(merged, strata=strata, per_item=False)
            summaries[count] = {
                "layer_indices": layers, "dof": dimensions.pop(), "baseline_settings": asdict(settings),
                "target_tuning": target.get(count), "norm_matched_radius": radius,
                "norm_calibration_split": "target" if count in target else "source",
                "benchmarks": results, "pooled": pooled,
            }
        return summaries, {"clean_forwards": 1, "posed_forwards": unseen.forwards - 1, "positions": unseen.positions}


def load_policy(spec, device):
    path = Path(spec.removeprefix("dwc_v2_1="))
    checkpoint = read_checkpoint(path)
    fraction = checkpoint["settings"]["controller"]["active_fraction"]
    if checkpoint.get("ablation", "none") != "none" or fraction != ACTIVE_FRACTION:
        raise ValueError("Use the full DWC-v2.1 checkpoint with active_fraction=0.25")
    theta = checkpoint["theta"].to(device)
    return DecentralizedController(), theta, {
        "schema": SCHEMA, "file": path.name, "sha256": file_digest(path), "generation": checkpoint["generation"],
        "data_sha256": checkpoint["settings"]["data_sha256"],
    }


def read_source_tuning(path, checkpoint, args=None):
    source = json.loads(path.read_bytes())
    if (source.get("kind") != SOURCE_TUNING_KIND or source.get("data_sha256") != checkpoint["data_sha256"]
            or source.get("checkpoint_sha256") != checkpoint["sha256"]):
        raise ValueError("Use revision tuning from the MiniCPM5-1B split and the evaluated checkpoint")
    ids = source["item_ids"]
    count = len(BANKS) * TUNE_PER_BANK
    if len(ids) != count or len(set(ids)) != count or json_digest(ids) != source["ids_sha256"]:
        raise ValueError("Invalid source tuning cohort")
    if args is not None and (source["budgets"], source["trials"], source["kl_penalty"]) != (
            list(args.budgets), args.trials, args.kl_penalty):
        raise ValueError("Evaluation must use the source tuning budgets, trial count and KL penalty")
    if set(source["settings"]) != set(BaselineSettings.__annotations__):
        raise ValueError("Source tuning must include all revision baseline settings")
    if any(not math.isfinite(v) or v <= 0. for v in (*source["settings"].values(), source["dwc_mean_step_l2"])):
        raise ValueError("Invalid source tuning settings or DWC step norm")
    return source


def load_backbone(key, device, model_dir=None):
    from transformers import AutoTokenizer

    if key == "minicpm5_1b":
        source = model_source(key, model_dir)
        tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
        raw = load_model(source, device)
        provider, decoder = PredictiveContrastBasis(raw, ablation="none"), raw
        identity, modeling = MODELS[key], {}
    else:
        spec = TRANSFER_MODELS[key]
        source, config, tokenizer = load_assets(spec)
        raw = load_transfer_model(spec, config, source, device)
        provider = UniversalContrastBasis(raw, ablation="none")
        decoder, identity = provider.decoder, (spec.repo, spec.revision)
        modeling = {name: file_digest(source / name) for name in spec.modeling_files}
    return raw, decoder, provider, tokenizer, {
        "model_key": key, "model": identity, "config_sha256": file_digest(source / "config.json"),
        "tokenizer_sha256": file_digest(source / "tokenizer.json"), "modeling_sha256": modeling,
        "device": str(device), "dtype": str(decoder.lm_head.weight.dtype), "attention": "sdpa",
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="minicpm5_1b", choices=("minicpm5_1b", *TRANSFER_MODELS))
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", required=True, metavar="PATH")
    outputs = parser.add_mutually_exclusive_group(required=True)
    outputs.add_argument("--out-json", type=Path)
    outputs.add_argument("--tune-output", type=Path, help="Calibrate the baseline settings on the 60 source items")
    parser.add_argument("--bank-dir", type=Path)
    parser.add_argument("--source-tuning-json", type=Path)
    parser.add_argument("--target-tune-items", type=int, default=0, help="Additional clean errors per benchmark")
    parser.add_argument("--target-tune-methods", nargs="+", choices=tuple(TARGET_METHODS),
                        default=list(TARGET_METHODS), help="Target-tuned baselines to calibrate when --target-tune-items > 0")
    parser.add_argument("--tier2-items", type=int, default=100)
    parser.add_argument("--benchmarks", nargs="+", choices=OFFICIAL, default=list(OFFICIAL))
    parser.add_argument("--prompt-format", choices=OFFICIAL_FORMATS, default="continuation")
    parser.add_argument("--kl-penalty", type=float, default=DEFAULT_KL_PENALTY)
    parser.add_argument("--budgets", nargs="+", type=int, default=[10, 20])
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--pose-batch", type=int, default=POSE_BATCH)
    parser.add_argument("--unseen-pose-batch", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    layers = parser.add_mutually_exclusive_group()
    layers.add_argument("--layer-subset", type=int)
    layers.add_argument("--layer-counts", nargs="+", type=int)
    args = parser.parse_args(argv)
    args.budgets = tuple(sorted(set(args.budgets)))
    args.layer_counts = tuple(args.layer_counts or (() if args.layer_subset is None else (args.layer_subset,)))
    if (min(args.trials, args.pose_batch, args.unseen_pose_batch, args.tier2_items) < 1
            or args.target_tune_items < 0 or any(b < 2 or b % 2 for b in args.budgets)):
        parser.error("Expected positive trials, batches and Tier 2 size, nonnegative tuning size and even budgets")
    if len(set(args.benchmarks)) != len(args.benchmarks) or len(set(args.layer_counts)) != len(args.layer_counts):
        parser.error("Specify distinct benchmarks and layer counts")
    if any(count < 1 for count in args.layer_counts) or not math.isfinite(args.kl_penalty) or args.kl_penalty < 0.:
        parser.error("Expected positive layer counts and a finite nonnegative KL coefficient")
    if args.model_dir is not None and args.model != "minicpm5_1b":
        parser.error("--model-dir is supported for the source decoder")
    if args.tune_output:
        if (args.model != "minicpm5_1b" or args.bank_dir is None or args.target_tune_items
                or args.source_tuning_json or len(args.layer_counts) > 1):
            parser.error("Source tuning requires --model minicpm5_1b, --bank-dir and at most one layer count")
    elif not args.source_tuning_json and not args.target_tune_items:
        parser.error("Provide --source-tuning-json, --target-tune-items, or both")
    return args


def run(args):
    from transformers import __version__ as transformers_version

    device = torch.device(args.device)
    controller, theta, checkpoint = load_policy(args.checkpoint, device)
    source = read_source_tuning(args.source_tuning_json, checkpoint, args) if args.source_tuning_json else None
    if args.tune_output:
        args.train_per_bank, args.holdout_per_bank, args.tune_per_bank = TRAIN_PER_BANK, HOLDOUT_PER_BANK, TUNE_PER_BANK
        args.max_length = MAX_LENGTH
        _, _, banks = load_training_data(args)
        if checkpoint["data_sha256"] != banks.fingerprint:
            raise ValueError("The source tuning split must come from the checkpoint's data partition")

    _, model, provider, tokenizer, identity = load_backbone(args.model, device, args.model_dir)
    suite = RevisionEvaluation(model, provider, tokenizer, controller, theta, args)
    identity.update(checkpoint=checkpoint, torch=str(torch.__version__), transformers=transformers_version)
    if args.tune_output:
        tuning = suite.tune(banks.rows("tune"), next(iter(suite.layer_groups)), GRIDS)
        return {**identity, **tuning, "kind": SOURCE_TUNING_KIND, "data_sha256": banks.fingerprint,
                "checkpoint_sha256": checkpoint["sha256"]}

    entries = {name: official_examples(tokenizer, name, args.prompt_format) for name in args.benchmarks}
    evaluation, tuning, clean_forwards = select_cohorts(
        model, entries, suite.anchors, suite.padding, args.pose_batch, args.tier2_items, args.target_tune_items,
    )
    if source:
        assert set(source["item_ids"]).isdisjoint(item_ids(evaluation) | item_ids(tuning))
    target = {}
    if args.target_tune_items:
        target_rows = [row for rows in tuning.values() for row in rows]
        selected_targets = tuple(TARGET_METHODS[m] for m in dict.fromkeys(args.target_tune_methods))
        methods = selected_targets if source else GRIDS
        for count in suite.layer_groups:
            print(f"Target-tuning {methods} on {len(target_rows)} disjoint errors (layers={count}) ...", flush=True)
            target[count] = suite.tune(target_rows, count, methods,
                                       fixed_outputs=source["fixed_scalar_outputs"] if source else None)
    results, kl_queries = suite.evaluate(evaluation, source, target)
    return {
        **identity, "budgets": args.budgets, "trials": args.trials, "seed": args.seed,
        "prompt_format": args.prompt_format, "kl_penalty": args.kl_penalty,
        "feedback": "gold margin gain minus the training-anchor KL penalty",
        "source_tuning": source, "metrics_order": REVISION_METRICS, "unseen_anchor_domains": UNSEEN_ANCHOR_DOMAINS,
        "unseen_kl_ledger": kl_queries,
        "official_cohorts": {key: {
            "dataset_revision": OFFICIAL_SHARDS[key][1], "records_sha256": official_checksum(key, args.prompt_format),
            "tier2_ids": [row.id for row in evaluation[key]], "target_tune_ids": [row.id for row in tuning[key]],
            "clean_forwards_to_select": clean_forwards[key],
        } for key in entries},
        "layer_subsets": results,
    }


def main(argv=None):
    args = parse_args(argv)
    path = args.tune_output or args.out_json
    with output_lock(path.parent):
        if path.exists():
            raise FileExistsError(f"Choose a new output file: {path}")
        write_json(path, run(args))


if __name__ == "__main__":
    main()

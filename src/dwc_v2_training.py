"""Antithetic ES training and resumable controller checkpoints."""

from contextlib import contextmanager
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
import time

import torch

if __package__:
    from .dwc_v2_controller import (ANCHORS, BasisProvider, DecisionBatch, DecisionOracle, DecentralizedController,
                                    NoisePlan, PredictiveContrastBasis, TrainSettings, edit_basis)
    from .dwc_v2_data import (MODELS, benchmark_exclusions, file_digest, load_banks, model_source, pad_token,
                              tokenize_anchors)
else:
    from dwc_v2_controller import (ANCHORS, BasisProvider, DecisionBatch, DecisionOracle, DecentralizedController,
                                   NoisePlan, PredictiveContrastBasis, TrainSettings, edit_basis)
    from dwc_v2_data import (MODELS, benchmark_exclusions, file_digest, load_banks, model_source, pad_token,
                             tokenize_anchors)


SCHEMA = 3


def atomic_write(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="wb", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as f:
        writer(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def save_checkpoint(path, data):
    atomic_write(path, lambda stream: torch.save(data, stream))


def read_checkpoint(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("schema") != SCHEMA or data["theta"].shape != (DecentralizedController.NUM_PARAMS,):
        raise ValueError(f"Expected DWC-v2.1 checkpoint schema {SCHEMA} with {DecentralizedController.NUM_PARAMS} parameters")
    return data


def cpu_copy(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: cpu_copy(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [cpu_copy(v) for v in obj]
    return obj


def rng_state(generator):
    state = {"rollout": generator.get_state(), "torch_cpu": torch.get_rng_state(), "python": random.getstate()}
    if generator.device.type == "cuda":
        state["torch_device"] = torch.cuda.get_rng_state(generator.device)
    return state


def restore_rng(generator, state):
    generator.set_state(state["rollout"])
    torch.set_rng_state(state["torch_cpu"])
    random.setstate(state["python"])
    if generator.device.type == "cuda":
        torch.cuda.set_rng_state(state["torch_device"], generator.device)


@contextmanager
def output_lock(path):
    path.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def load_model(source, device):
    from transformers import AutoModelForCausalLM

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    return AutoModelForCausalLM.from_pretrained(source, local_files_only=True, dtype=dtype,
                                                attn_implementation="sdpa").to(device).eval().requires_grad_(False)


def load_training_data(args):
    if args.bank_dir is None:
        raise ValueError("Supply --bank-dir pointing to the indexed JSONL banks")
    from transformers import AutoTokenizer

    source = model_source("minicpm5_1b", args.model_dir)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    banks = load_banks(args.bank_dir, source, tokenizer, benchmark_exclusions(), train=args.train_per_bank,
                       holdout=args.holdout_per_bank, tune=args.tune_per_bank, max_length=args.max_length)
    return source, tokenizer, banks


def capture_prompt(model, provider: BasisProvider, row):
    prompt = torch.tensor([row.prompt], dtype=torch.long, device=model.lm_head.weight.device)
    return provider.capture(prompt, choice_tokens=row.choice_tokens)


@torch.no_grad()
def episode(model, row, provider, controller, theta, generator, args, anchors, padding, *, paired=False):
    basis = capture_prompt(model, provider, row)
    batch = DecisionBatch(model, row, anchors, padding, args.pose_batch)
    baseline, anchor_logp = batch.clean()
    with edit_basis(basis) as editor:
        oracle = DecisionOracle(batch, editor, baseline, anchor_logp, ablation=args.ablation, training=True)
        trials = len(theta.reshape(-1, controller.NUM_PARAMS)) // (2 if paired else 1)
        noise = NoisePlan.draw(args.steps, trials, basis.features.shape[:2], generator, paired=paired)
        result = controller.rollout(basis.features, theta, noise, oracle)
        if len(oracle.history) != args.steps:
            raise RuntimeError("Invalid feedback accounting")
    return result.first_score, result.best_score, oracle


@torch.no_grad()
def es_generation(model, provider, controller, theta, optimizer, generator, args, rows, anchors, padding):
    eps = torch.randn(args.pop_pairs, theta.numel(), generator=generator, device=theta.device)
    population = torch.cat((theta + args.sigma * eps, theta - args.sigma * eps))
    fits = []
    for row in rows:
        first, final, _ = episode(model, row, provider, controller, population, generator, args, anchors, padding,
                                  paired=True)
        fits.append(.6 * first + .4 * final)
    fitness = torch.stack(fits).mean(0)
    if not torch.isfinite(fitness).all():
        raise FloatingPointError("Non-finite ES fitness")
    plus, minus = fitness.chunk(2)
    gradient = (plus - minus) @ eps / (2 * args.pop_pairs * args.sigma)
    theta.grad = -gradient / gradient.norm().clamp_min(1.)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return fitness.mean().item()


@torch.no_grad()
def validate(model, provider, controller, theta, args, holdout, anchors, padding, cache=None):
    rng = torch.Generator(device=theta.device).manual_seed(args.order_seed + 177)
    stats = []
    for idx, row in enumerate(holdout):
        if cache is not None and idx in cache:
            basis, batch, baseline, anchor_logp = cache[idx]
        else:
            basis = capture_prompt(model, provider, row)
            batch = DecisionBatch(model, row, anchors, padding, args.pose_batch)
            baseline, anchor_logp = batch.clean()
            if cache is not None:
                cache[idx] = (basis, batch, baseline, anchor_logp)
        with edit_basis(basis) as editor:
            oracle = DecisionOracle(batch, editor, baseline, anchor_logp, ablation=args.ablation, training=True)
            noise = NoisePlan.draw(args.steps, 1, basis.features.shape[:2], rng, paired=False)
            result = controller.rollout(basis.features, theta, noise, oracle)
            if len(oracle.history) != args.steps:
                raise RuntimeError("Invalid feedback accounting")
        first, final = result.first_score, result.best_score
        base = oracle.baseline
        b0 = oracle.history[0][1]
        guided = oracle.selected(args.steps)
        stats.append(torch.cat((first, final, base.correct(row.gold), b0.correct(row.gold), guided.correct(row.gold),
                                b0.margin(row.gold) - base.margin(row.gold), guided.margin(row.gold) - base.margin(row.gold),
                                b0.kl, guided.kl)))
    keys = ("fitness_B0", "fitness_guided", "accuracy_clean", "accuracy_B0", "accuracy_guided",
            "margin_gain_B0", "margin_gain_guided", "anchor_kl_B0", "anchor_kl_guided")
    metrics = dict(zip(keys, torch.stack(stats).mean(0).tolist()))
    return metrics


@torch.no_grad()
def train(model, provider: BasisProvider, banks, args, anchors, padding, identity):
    settings = {"controller": asdict(TrainSettings(**{k: getattr(args, k) for k in asdict(TrainSettings())})),
                "adam": {"betas": [.9, .999], "eps": 1e-8}, "data_sha256": banks.fingerprint, "identity": identity,
                "dtype": str(model.lm_head.weight.dtype), "device_type": model.lm_head.weight.device.type,
                "anchor_token_ids": [list(row) for row in anchors], "padding_id": padding}
    return _train_locked(model, provider, banks, args, anchors, padding, settings)


@torch.no_grad()
def _train_locked(model, provider, banks, args, anchors, padding, settings):
    controller = DecentralizedController(active_fraction=args.active_fraction, ablation=args.ablation)
    device = model.lm_head.weight.device
    generator = torch.Generator(device=device).manual_seed(args.seed)
    theta = controller.initialize(generator)
    optimizer = torch.optim.Adam([theta], lr=args.lr, weight_decay=args.weight_decay)
    group = args.problems_per_gen
    rows = banks.rows("train", args.generations * group, args.order_seed)
    holdout = banks.rows("holdout")
    best_path, final_path = args.out_dir / "best.pt", args.out_dir / "final.pt"

    def snapshot(generation, metrics, best_score):
        return dict(schema=SCHEMA, theta=cpu_copy(theta), adam=cpu_copy(optimizer.state_dict()),
                    generation=generation, rng_state=rng_state(generator), best_score=best_score,
                    ablation=args.ablation, settings=settings, metrics=metrics)

    with output_lock(args.out_dir):
        best = None
        start = 0
        if args.resume:
            saved = read_checkpoint(args.resume)
            if saved["settings"] != settings or saved["ablation"] != args.ablation:
                raise ValueError("Resume requires the same model, data, device type and controller/training settings")
            start = saved["generation"]
            if start >= args.generations:
                raise ValueError("--generations must exceed the saved generation")
            if final_path.exists() and read_checkpoint(final_path)["generation"] > start:
                raise ValueError("A newer final checkpoint already exists in this output directory")
            if best_path.exists() and read_checkpoint(best_path)["settings"] != settings:
                raise ValueError("The output directory belongs to a different training run")
            theta.copy_(saved["theta"])
            optimizer.load_state_dict(cpu_copy(saved["adam"]))
            restore_rng(generator, saved["rng_state"])
            best = saved.get("best_checkpoint") or saved
        elif best_path.exists() or final_path.exists():
            raise FileExistsError("Training output already contains checkpoints. Use --resume or a new directory.")

        print(json.dumps(banks.report(len(rows), args.order_seed), allow_nan=False), flush=True)
        holdout_cache = {}
        for generation in range(start + 1, args.generations + 1):
            t0 = time.monotonic()
            start_row = (generation - 1) * group
            fitness = es_generation(model, provider, controller, theta, optimizer, generator, args,
                                    rows[start_row:start_row + group], anchors, padding)
            print(f"generation={generation}/{args.generations} fitness={fitness:+.6f} seconds={time.monotonic()-t0:.2f}",
                  flush=True)
            scheduled = generation == 1 or generation % args.eval_every == 0
            if scheduled or generation == args.generations:
                metrics = validate(model, provider, controller, theta, args, holdout, anchors, padding,
                                   cache=holdout_cache)
                score = .6 * metrics["fitness_B0"] + .4 * metrics["fitness_guided"]
                print(json.dumps(dict(generation=generation, selection_score=score, **metrics), allow_nan=False), flush=True)
                if scheduled and (best is None or score > best["best_score"]):
                    best = snapshot(generation, metrics, score)
                    save_checkpoint(best_path, best)
        if not best_path.exists():
            save_checkpoint(best_path, best)
        final = snapshot(args.generations, metrics, best["best_score"])
        if best["generation"] != args.generations:
            final["best_checkpoint"] = best
        save_checkpoint(final_path, final)
    return final


def run(args):
    if args.cpu_smoke_test:
        if __package__:
            from .dwc_v2_smoke import cpu_smoke_test
        else:
            from dwc_v2_smoke import cpu_smoke_test
        return cpu_smoke_test(args)
    source, tokenizer, banks = load_training_data(args)
    device = torch.device(args.device)
    model = load_model(source, device)
    identity = {"model": MODELS["minicpm5_1b"], "config_sha256": file_digest(source / "config.json"),
                "tokenizer_sha256": file_digest(source / "tokenizer.json"),
                "torch": str(torch.__version__), "attention": "sdpa"}
    provider = PredictiveContrastBasis(model, args.ablation)
    return train(model, provider, banks, args, tokenize_anchors(tokenizer, ANCHORS), pad_token(tokenizer), identity)

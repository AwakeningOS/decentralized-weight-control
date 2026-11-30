"""Standalone Centipede V5 paper evaluation suite:
1. MiniCPM5-1B (504 joints): SWAG unseen 20 (B=0,10,20,30) + ARC-Challenge near-miss 20 (B=0,10,20)
2. Qwen/Qwen2.5-1.5B (588 joints): Zero-shot transfer on 20 unsolved SWAG problems (B=0,10,20)
3. Qwen/Qwen2.5-3B (756 joints): Zero-shot transfer on 20 unsolved SWAG problems (B=0,10,20)
Every suite compares Untrained V5 theta_0 vs Trained V5 best.pt vs Tuned 1-Point Hill Climbing (0.35).
"""
import argparse
from contextlib import closing
import gc
import json
from pathlib import Path
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import knob_robot_1b_v3_centipede as v3
import knob_robot_1b_v4_pain as v4
import knob_robot_1b_v5_intrinsic as v5


@torch.no_grad()
def random_v5_theta(device, seed=42):
    rng = torch.Generator(device=device).manual_seed(seed)
    theta = torch.randn(v5.NUM_PARAMS, device=device, generator=rng) * 0.10
    for bias in v5.unpack(theta)[1::2]:
        bias.zero_()
    return theta


@torch.no_grad()
def eval_problems(body, problems, theta_trained, theta_untrained, budgets, trials=8, hill_step=0.35, seed=2026):
    keys = ("flip_rate", "nll_drop", "improved_fraction", "initial_margin", "final_margin", "anchor_kl")
    buckets = {}

    def add(name, vec):
        buckets.setdefault(name, []).append(vec)

    rng = torch.Generator(device=body.device).manual_seed(seed)
    max_b = max(budgets)
    for p in problems:
        clean = body.capture(p.gold[:, :p.cut])
        baseline = body.score(p.gold, p.cut)
        init_margin = body.score(p.wrong, p.cut) - baseline

        def record(name, pose, nll, kl):
            margin = body.score(p.wrong, p.cut, clean.directions, pose) - nll
            drop = baseline - nll
            flip = (init_margin <= 0) & (margin > 0)
            add(name, torch.stack((
                flip.float().mean(), drop.mean(), (drop > 0).float().mean(),
                init_margin.mean(), margin.mean(), kl.mean(),
            )))

        # B=0 Label-Free (deterministic, zero gold feedback)
        for tag, th in (("untrained", theta_untrained), ("trained", theta_trained)):
            pose0, _ = v5.reflex(clean, v5.unpack(th))
            nll0 = body.score(p.gold, p.cut, clean.directions, pose0)
            kl0 = body.anchor_kl(clean.directions, pose0)
            record(f"{tag}_B0", pose0, nll0, kl0)

        noise = torch.randn(max_b, trials, body.num_joints, device=body.device, generator=rng)
        for b in budgets:
            res_u = v5.guided(body, p, clean, baseline, theta_untrained.expand(trials, -1), noise[1:b])
            record(f"untrained_B{b}", res_u.best_w, res_u.best_nll, res_u.best_kl)

            res_t = v5.guided(body, p, clean, baseline, theta_trained.expand(trials, -1), noise[1:b])
            record(f"trained_B{b}", res_t.best_w, res_t.best_nll, res_t.best_kl)

            pose_h, nll_h = v5.hill_climb(body, p, clean, baseline, noise[:b], hill_step)
            record(f"hill_B{b}", pose_h, nll_h, body.anchor_kl(clean.directions, pose_h))

    summary = {name: dict(zip(keys, torch.stack(vals).mean(0).tolist())) for name, vals in buckets.items()}
    return dict(num_problems=len(problems), trials=trials, hill_step=hill_step, results=summary)


@torch.no_grad()
def build_arc_nearmisses(body, tokenizer, device, target_n=20):
    import pyarrow.parquet as pq
    parquet_files = sorted(Path.home().glob(".cache/huggingface/hub/datasets--allenai--ai2_arc/snapshots/*/ARC-Challenge/validation-*.parquet"))
    if not parquet_files:
        raise FileNotFoundError("Cached ARC-Challenge validation parquet not found")
    rows = pq.read_table(parquet_files[-1]).to_pylist()
    bos = [] if tokenizer.bos_token_id is None else [tokenizer.bos_token_id]
    candidates = []
    for idx, ex in enumerate(rows):
        labels = ex["choices"]["label"]
        texts = ex["choices"]["text"]
        if ex["answerKey"] not in labels:
            continue
        gold_idx = labels.index(ex["answerKey"])
        prompt = f"Question: {ex['question']}\nAnswer:"
        p_ids = bos + tokenizer.encode(prompt, add_special_tokens=False)
        cut = len(p_ids)
        if cut < 4:
            continue
        scored = []
        for ci, txt in enumerate(texts):
            c_ids = tokenizer.encode(" " + txt.strip(), add_special_tokens=False)
            if not c_ids:
                continue
            full = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
            nll = body.score(full, cut).item()
            scored.append((ci, nll, full))
        gold_entry = [x for x in scored if x[0] == gold_idx]
        wrong_entries = [x for x in scored if x[0] != gold_idx]
        if not gold_entry or not wrong_entries:
            continue
        _, g_nll, g_full = gold_entry[0]
        _, w_nll, w_full = min(wrong_entries, key=lambda x: x[1])
        margin = w_nll - g_nll
        if -0.35 <= margin < -0.005:
            candidates.append(v3.Problem(f"arc_{idx}", margin, g_full, w_full, cut))
    candidates.sort(key=lambda p: -p.base_margin)
    return candidates[:target_n]


def print_table(title, suite):
    print(f"\n=== {title} (n={suite['num_problems']}, trials={suite['trials']}) ===", flush=True)
    print(f"{'Method':16s} | {'flip':>6s} | {'NLL_drop':>8s} | {'init_m':>7s} | {'final_m':>7s} | {'anchor_KL':>9s}")
    for name, m in suite["results"].items():
        print(f"{name:16s} | {m['flip_rate']:6.1%} | {m['nll_drop']:+8.4f} | "
              f"{m['initial_margin']:+7.4f} | {m['final_margin']:+7.4f} | {m['anchor_kl']:9.5f}", flush=True)


@torch.no_grad()
def run_model(model_key, model_id, revision, swag_data, theta_trained, device, trials, hill_step, run_arc=False):
    t0 = time.monotonic()
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval().requires_grad_(False)
    theta_untrained = random_v5_theta(device, seed=42)
    out = {}
    with closing(v5.IntrinsicBody(model)) as body:
        body.prepare_anchors([tok.encode(s, add_special_tokens=True) for s in v4.ANCHORS])
        out["segments"] = body.num_segments
        out["joints"] = body.num_joints
        print(f"\nLoaded {model_key} ({model_id}): {body.num_segments} segs x 3 = {body.num_joints} joints", flush=True)

        if model_key == "minicpm5_1b":
            swag_probs = v3.encode_problems(swag_data["test"], tok, device)
            budgets = (10, 20, 30)
        else:
            cands = v3.encode_problems(swag_data["train"] + swag_data["test"], tok, device)
            unsolved = [p for p in cands if (body.score(p.wrong, p.cut) - body.score(p.gold, p.cut)).item() < 0]
            swag_probs = unsolved[:20]
            budgets = (10, 20)

        out["swag"] = eval_problems(body, swag_probs, theta_trained, theta_untrained, budgets, trials, hill_step)
        print_table(f"{model_key} SWAG ({body.num_joints} joints)", out["swag"])

        if run_arc:
            arc_probs = build_arc_nearmisses(body, tok, device, target_n=20)
            out["arc_challenge"] = eval_problems(body, arc_probs, theta_trained, theta_untrained, (10, 20), trials, hill_step)
            print_table(f"{model_key} ARC-Challenge near-miss ({body.num_joints} joints)", out["arc_challenge"])

    del model
    gc.collect()
    torch.cuda.empty_cache()
    out["elapsed_sec"] = round(time.monotonic() - t0, 1)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, default=Path("results/v5_intrinsic_run1/best.pt"))
    ap.add_argument("--swag-json", type=Path, default=Path("data/problems_1b_nearmiss.json"))
    ap.add_argument("--out-json", type=Path, default=Path("results/v5_paper_eval_suite.json"))
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--hill-step", type=float, default=0.35)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    theta_trained = ckpt["theta"].reshape(v5.NUM_PARAMS).to(device=device, dtype=torch.float32)
    swag_data = json.loads(args.swag_json.read_text())

    local_minicpm = Path("/mnt/experiments/MINICPM5_1B_NATURAL_V22_20261125/model") / v4.REVISION
    minicpm_src = str(local_minicpm) if local_minicpm.is_dir() else "openbmb/MiniCPM5-1B-Base"

    report = dict(
        checkpoint=str(args.ckpt),
        generation=ckpt.get("generation"),
        num_params=v5.NUM_PARAMS,
        suites={},
    )
    report["suites"]["minicpm5_1b"] = run_model(
        "minicpm5_1b", minicpm_src, v4.REVISION, swag_data, theta_trained, device, args.trials, args.hill_step, run_arc=True
    )
    report["suites"]["qwen25_1_5b"] = run_model(
        "qwen25_1_5b", "Qwen/Qwen2.5-1.5B", None, swag_data, theta_trained, device, args.trials, args.hill_step, run_arc=False
    )
    report["suites"]["qwen25_3b"] = run_model(
        "qwen25_3b", "Qwen/Qwen2.5-3B", None, swag_data, theta_trained, device, args.trials, args.hill_step, run_arc=False
    )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved full standalone paper suite to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()

"""Unified, paired evaluation suite for Decentralized Weight Control (DWC).

Evaluates all methods on the EXACT SAME problems, EXACT SAME prompt-conditioned
orthonormal rank-3 subspace, and EXACT SAME noise bank:
  - Untrained DWC (theta_0)
  - Two-Point SPSA (matched budget B, step=0.5, perturb=0.2)
  - Elitist (1+1)-ES (matched budget B, step=0.35)
  - Any set of DWC checkpoints (full 3-seed + unified ablations, auto-reading
    each checkpoint's saved `ablation` flag).

Supports:
  - SWAG unseen 20 (pinned continuity split)
  - HellaSwag validation (N=100 initially misclassified)
  - ARC-Challenge validation+test (N=100 initially misclassified)
  - OpenBookQA validation+test (N=100 initially misclassified)

Saves results atomically after each (model, benchmark) pair and computes
paired bootstrap 95% confidence intervals.
"""
import argparse
from contextlib import closing
import gc
import glob
import json
import math
import os
from pathlib import Path
import time

import torch
from torch import nn

import dwc_depth_coupled as v3
import dwc_kl_regularized as v4
import dwc_controller as dwc


KEYS = ("flip_rate", "nll_drop", "improved_fraction", "initial_margin", "final_margin", "anchor_kl")


@torch.no_grad()
def random_dwc_theta(device, seed=42):
    rng = torch.Generator(device=device).manual_seed(seed)
    theta = torch.randn(dwc.NUM_PARAMS, device=device, generator=rng) * 0.10
    for bias in dwc.unpack(theta)[1::2]:
        bias.zero_()
    return theta


def paired_bootstrap_ci(vals_a, vals_b, n_boot=2000, seed=12345):
    """95% paired bootstrap CI for mean(vals_a - vals_b)."""
    diff = torch.tensor(vals_a, dtype=torch.float64) - torch.tensor(vals_b, dtype=torch.float64)
    n = len(diff)
    if n == 0:
        return [0.0, 0.0, 0.0]
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, n, (n_boot, n), generator=g)
    means = diff[idx].mean(dim=1)
    lo = float(torch.quantile(means, 0.025).item())
    hi = float(torch.quantile(means, 0.975).item())
    return [float(diff.mean().item()), lo, hi]


def load_parquet_rows(patterns):
    import pyarrow.parquet as pq
    rows = []
    for pat in patterns:
        for f in sorted(glob.glob(os.path.expanduser(pat))):
            t = pq.read_table(f)
            cols = t.column_names
            for i in range(len(t)):
                rows.append({c: t[c][i].as_py() for c in cols})
    return rows


def iter_benchmark_candidates(benchmark):
    """Yield (qid, prompt, gold_text, wrong_texts) deterministically."""
    if benchmark == "hellaswag":
        rows = load_parquet_rows([
            "~/.cache/huggingface/hub/datasets--Rowan--hellaswag/snapshots/*/data/validation*.parquet",
        ])
        for row in rows:
            lbl = row.get("label", "")
            if str(lbl) not in ("0", "1", "2", "3"):
                continue
            g = int(lbl)
            ends = row["endings"]
            if len(ends) < 2:
                continue
            prompt = row["ctx"]
            yield f"hellaswag_{row['ind']}", prompt, " " + ends[g], [" " + e for i, e in enumerate(ends) if i != g]
    elif benchmark == "arc_challenge":
        rows = load_parquet_rows([
            "~/.cache/huggingface/hub/datasets--allenai--ai2_arc/snapshots/*/ARC-Challenge/validation*.parquet",
            "~/.cache/huggingface/hub/datasets--allenai--ai2_arc/snapshots/*/ARC-Challenge/test*.parquet",
        ])
        for row in rows:
            labels = row["choices"]["label"]
            texts = row["choices"]["text"]
            ans = row["answerKey"]
            if ans not in labels:
                continue
            g = labels.index(ans)
            prompt = f"Question: {row['question']}\nAnswer:"
            yield f"arc_{row['id']}", prompt, " " + texts[g], [" " + t for i, t in enumerate(texts) if i != g]
    elif benchmark == "openbookqa":
        rows = load_parquet_rows([
            "~/.cache/huggingface/hub/datasets--allenai--openbookqa/snapshots/*/main/validation*.parquet",
            "~/.cache/huggingface/hub/datasets--allenai--openbookqa/snapshots/*/main/test*.parquet",
        ])
        for row in rows:
            labels = row["choices"]["label"]
            texts = row["choices"]["text"]
            ans = row["answerKey"]
            if ans not in labels:
                continue
            g = labels.index(ans)
            prompt = f"Question: {row['question_stem']}\nAnswer:"
            yield f"obqa_{row['id']}", prompt, " " + texts[g], [" " + t for i, t in enumerate(texts) if i != g]
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")


@torch.no_grad()
def select_misclassified(body, tokenizer, benchmark, limit=100, max_scan=1200):
    """Select `limit` initially misclassified problems (gold NLL >= best distractor NLL)."""
    selected = []
    scanned = 0
    for qid, prompt, gold_text, wrong_texts in iter_benchmark_candidates(benchmark):
        if len(selected) >= limit or scanned >= max_scan:
            break
        scanned += 1
        p_ids = tokenizer.encode(prompt, add_special_tokens=True)
        g_ids = tokenizer.encode(prompt + gold_text, add_special_tokens=True)
        if len(g_ids) <= len(p_ids) or len(p_ids) < 2 or len(g_ids) > 256:
            continue
        gold_t = torch.tensor([g_ids], device=body.device, dtype=torch.long)
        g_nll = body.score(gold_t, len(p_ids)).item()
        best_wrong_t, best_wrong_nll = None, float("inf")
        for wt in wrong_texts:
            w_ids = tokenizer.encode(prompt + wt, add_special_tokens=True)
            if len(w_ids) <= len(p_ids) or len(w_ids) > 256:
                continue
            wt_t = torch.tensor([w_ids], device=body.device, dtype=torch.long)
            w_nll = body.score(wt_t, len(p_ids)).item()
            if w_nll < best_wrong_nll:
                best_wrong_nll = w_nll
                best_wrong_t = wt_t
        if best_wrong_t is None:
            continue
        margin = best_wrong_nll - g_nll
        if margin <= 0.0:
            selected.append(v3.Problem(qid, margin, gold_t, best_wrong_t, len(p_ids)))
    return selected


@torch.no_grad()
def eval_suite_on_problems(body, problems, checkpoints, theta_untrained, budgets,
                           trials=4, hill_step=0.35, spsa_step=0.5, spsa_perturb=0.2, seed=2026):
    """Paired evaluation across all methods on `problems`."""
    per_item = {}
    rng = torch.Generator(device=body.device).manual_seed(seed)

    def push(key, vec):
        per_item.setdefault(key, []).append(vec.cpu().tolist())

    for p in problems:
        clean = body.capture(p.gold[:, :p.cut])
        baseline = body.score(p.gold, p.cut)
        init_margin = body.score(p.wrong, p.cut) - baseline

        def score_pose(key, pose, nll, kl):
            margin = body.score(p.wrong, p.cut, clean.directions, pose) - nll
            drop = baseline - nll
            flip = (init_margin <= 0) & (margin > 0)
            push(key, torch.stack((
                flip.float().mean(), drop.mean(), (drop > 0).float().mean(),
                init_margin.mean(), margin.mean(), kl.mean()
            )))

        # B=0 label-free: untrained + every checkpoint
        pose0, _ = dwc.reflex(clean, dwc.unpack(theta_untrained), ablation="none")
        score_pose("untrained_B0", pose0, body.score(p.gold, p.cut, clean.directions, pose0),
                   body.anchor_kl(clean.directions, pose0))
        for name, (theta_c, ab_c) in checkpoints.items():
            pc, _ = dwc.reflex(clean, dwc.unpack(theta_c), ablation=ab_c)
            score_pose(f"{name}_B0", pc, body.score(p.gold, p.cut, clean.directions, pc),
                       body.anchor_kl(clean.directions, pc))

        max_b = max(budgets) if budgets else 0
        if max_b > 0:
            noise = torch.randn(max_b, trials, body.num_joints, device=body.device, generator=rng)
            for b in budgets:
                # Untrained DWC
                ru = dwc.guided(body, p, clean, baseline, theta_untrained.expand(trials, -1),
                                noise[1:b], ablation="none")
                score_pose(f"untrained_B{b}", ru.best_w, ru.best_nll, ru.best_kl)
                # Two-Point SPSA (same subspace, exact budget B)
                ps, ns = dwc.spsa_search(body, p, clean, noise[:b], step=spsa_step, perturb=spsa_perturb)
                score_pose(f"spsa_B{b}", ps, ns, body.anchor_kl(clean.directions, ps))
                # Elitist (1+1)-ES (same subspace, exact budget B)
                ph, nh = dwc.hill_climb(body, p, clean, baseline, noise[:b], hill_step)
                score_pose(f"elitist_es_B{b}", ph, nh, body.anchor_kl(clean.directions, ph))
                # Every DWC checkpoint (full seeds + ablations)
                for name, (theta_c, ab_c) in checkpoints.items():
                    rc = dwc.guided(body, p, clean, baseline, theta_c.expand(trials, -1),
                                    noise[1:b], ablation=ab_c)
                    score_pose(f"{name}_B{b}", rc.best_w, rc.best_nll, rc.best_kl)

    summary = {}
    for key, rows in per_item.items():
        t = torch.tensor(rows, dtype=torch.float64)
        summary[key] = dict(zip(KEYS, t.mean(0).tolist()))

    # Paired bootstrap 95% CIs on flip_rate (index 0) and nll_drop (index 1)
    ci = {}
    for name in checkpoints:
        if f"{name}_B0" in per_item and "untrained_B0" in per_item:
            a_imp = [r[2] for r in per_item[f"{name}_B0"]]
            b_imp = [r[2] for r in per_item["untrained_B0"]]
            a_flip = [r[0] for r in per_item[f"{name}_B0"]]
            b_flip = [r[0] for r in per_item["untrained_B0"]]
            ci[f"{name}_vs_untrained_B0"] = {
                "flip_rate_diff_ci95": paired_bootstrap_ci(a_flip, b_flip),
                "improved_frac_diff_ci95": paired_bootstrap_ci(a_imp, b_imp),
            }
        for b in budgets:
            if f"{name}_B{b}" in per_item and f"elitist_es_B{b}" in per_item:
                a_flip = [r[0] for r in per_item[f"{name}_B{b}"]]
                b_flip = [r[0] for r in per_item[f"elitist_es_B{b}"]]
                a_m = [r[4] for r in per_item[f"{name}_B{b}"]]
                b_m = [r[4] for r in per_item[f"elitist_es_B{b}"]]
                ci[f"{name}_vs_elitist_es_B{b}"] = {
                    "flip_rate_diff_ci95": paired_bootstrap_ci(a_flip, b_flip),
                    "final_margin_diff_ci95": paired_bootstrap_ci(a_m, b_m),
                }
    return {"items": len(problems), "trials": trials, "results": summary, "paired_ci95": ci}


def atomic_write_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


@torch.no_grad()
def cpu_smoke_test():
    class Backbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(32, 12)
            self.layers = nn.ModuleList(nn.Sequential(nn.Linear(12, 16), nn.Tanh(), nn.Linear(16, 12))
                                        for _ in range(2))

        def forward(self, input_ids, use_cache=False):
            x = self.embed(input_ids)
            for layer in self.layers:
                x = x + layer(x.cumsum(1) / torch.arange(1, x.shape[1] + 1)[:, None])
            return type("Out", (), {"last_hidden_state": x})()

    torch.set_num_threads(1)
    torch.default_generator.manual_seed(7)
    model = nn.Module()
    model.model, model.lm_head = Backbone(), nn.Linear(12, 32)
    probs = [
        v3.Problem("p1", -0.2, torch.tensor([[1, 3, 2, 4, 5, 6]]),
                   torch.tensor([[1, 3, 2, 4, 7, 8]]), 4),
        v3.Problem("p2", -0.1, torch.tensor([[2, 5, 1, 3, 9, 10]]),
                   torch.tensor([[2, 5, 1, 3, 11, 12]]), 4),
    ]
    theta0 = random_dwc_theta(torch.device("cpu"), seed=42)
    theta1 = random_dwc_theta(torch.device("cpu"), seed=99)
    with closing(dwc.IntrinsicBody(model)) as body:
        body.prepare_anchors([list(range(2, 11)), list(range(15, 23))])
        res = eval_suite_on_problems(
            body, probs,
            checkpoints={"dwc_full": (theta1, "none"), "ab_nocoup": (theta1, "no-coupling")},
            theta_untrained=theta0, budgets=(4,), trials=2, seed=2026,
        )
    assert res["items"] == 2
    for key in ("untrained_B0", "dwc_full_B0", "spsa_B4", "elitist_es_B4", "dwc_full_B4", "ab_nocoup_B4"):
        assert key in res["results"], f"missing {key}"
    assert "dwc_full_vs_elitist_es_B4" in res["paired_ci95"]
    print("eval_dwc_unified CPU smoke test PASSED:", list(res["results"].keys()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cpu-smoke-test", action="store_true")
    ap.add_argument("--checkpoints", nargs="+", default=[],
                    help="List of name=path pairs (e.g. seed42=results/dwc_seed42/best.pt)")
    ap.add_argument("--models", nargs="+", default=["minicpm5_1b", "qwen25_1_5b", "qwen25_3b"])
    ap.add_argument("--benchmarks", nargs="+", default=["swag20", "hellaswag", "arc_challenge", "openbookqa"])
    ap.add_argument("--n-items", type=int, default=100)
    ap.add_argument("--trials", type=int, default=4)
    ap.add_argument("--budgets", nargs="+", type=int, default=[10, 20])
    ap.add_argument("--swag-json", type=Path, default=Path("data/swag_near_boundary_20.json"))
    ap.add_argument("--out-json", type=Path, default=Path("results/dwc_unified_n100.json"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if args.cpu_smoke_test:
        return cpu_smoke_test()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    ckpts_cpu = {}
    ckpt_meta = {}
    for spec in args.checkpoints:
        name, path = spec.split("=", 1)
        c = torch.load(path, map_location="cpu", weights_only=True)
        ab = c.get("ablation", "none")
        ckpts_cpu[name] = (c["theta"].reshape(dwc.NUM_PARAMS).float(), ab)
        ckpt_meta[name] = {"path": path, "generation": int(c.get("generation", -1)), "ablation": ab}

    out = {"checkpoints": ckpt_meta, "n_items": args.n_items, "trials": args.trials,
           "budgets": args.budgets, "suites": {}}
    if args.out_json.is_file():
        try:
            prev = json.loads(args.out_json.read_text())
            if isinstance(prev, dict) and "suites" in prev:
                out["suites"] = prev["suites"]
        except Exception:
            pass

    model_specs = {
        "minicpm5_1b": (str(v4.SNAPSHOT) if v4.SNAPSHOT.is_dir() else "openbmb/MiniCPM5-1B-Base",
                        {"revision": v4.REVISION} if not v4.SNAPSHOT.is_dir() else {"local_files_only": True}),
        "qwen25_1_5b": ("Qwen/Qwen2.5-1.5B", {}),
        "qwen25_3b": ("Qwen/Qwen2.5-3B", {}),
    }

    for mkey in args.models:
        source, load_kw = model_specs[mkey]
        t0 = time.monotonic()
        print(f"\n=== [{mkey}] Loading {source} ===", flush=True)
        tok = AutoTokenizer.from_pretrained(source, **load_kw)
        model = AutoModelForCausalLM.from_pretrained(
            source, attn_implementation="sdpa",
            dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            **load_kw,
        ).to(device)
        ckpts_dev = {k: (th.to(device), ab) for k, (th, ab) in ckpts_cpu.items()}
        theta_untr = random_dwc_theta(device, seed=42)

        with closing(dwc.IntrinsicBody(model)) as body:
            body.prepare_anchors([tok.encode(s, add_special_tokens=True) for s in v4.ANCHORS])
            suite_entry = out["suites"].setdefault(mkey, {"segments": body.num_segments, "dof": body.num_joints})
            for bench in args.benchmarks:
                if bench == "swag20":
                    if mkey != "minicpm5_1b":
                        continue
                    split = json.loads(args.swag_json.read_bytes())
                    probs = v3.encode_problems(split["test"], tok, device)
                    b_list = tuple(sorted(set(args.budgets) | {10, 20, 30}))
                else:
                    probs = select_misclassified(body, tok, bench, limit=args.n_items)
                    b_list = tuple(args.budgets)
                print(f"  -> [{mkey} | {bench}] evaluating {len(probs)} items, budgets={b_list} ...", flush=True)
                tb = time.monotonic()
                suite_entry[bench] = eval_suite_on_problems(
                    body, probs, ckpts_dev, theta_untr, budgets=b_list, trials=args.trials
                )
                suite_entry[bench]["elapsed_sec"] = round(time.monotonic() - tb, 1)
                atomic_write_json(args.out_json, out)
                print(f"  <- [{mkey} | {bench}] done in {suite_entry[bench]['elapsed_sec']}s", flush=True)

        suite_entry["total_elapsed_sec"] = round(time.monotonic() - t0, 1)
        atomic_write_json(args.out_json, out)
        del model, tok, ckpts_dev
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\nAll unified evaluations saved to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()

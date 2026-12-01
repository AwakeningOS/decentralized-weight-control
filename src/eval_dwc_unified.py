"""Unified, two-tier evaluation suite for Decentralized Weight Control (DWC).

Tier 1 (Part A) — Zero-Feedback (B=0) Official Benchmark Evaluation:
  Evaluates unmodified official splits WITHOUT cherry-picking:
    - ARC-Challenge official test (1,172 items)
    - OpenBookQA official test (500 items)
    - HellaSwag validation (1,000 items)
  Batches all policies (baseline=0, untrained theta_0, 3-seed DWC, 3 ablations)
  through a single forward pass per choice for exact, fast comparison of:
    - Official multiple-choice accuracy (Before -> After, delta, 95% paired CI)
    - Mean gold NLL drop, fraction improved, and anchor KL divergence.

Tier 2 (Part B) — Scalar-Feedback (B=10, 20) Matched-Budget Control Comparison:
  Evaluates N=200 initially misclassified items per benchmark (600 pooled items)
  plus pinned SWAG 20 (B=0,10,20,30) on the EXACT SAME problems, EXACT SAME
  orthonormal rank-3 subspace, and EXACT SAME noise bank across:
    - Untrained DWC (theta_0)
    - Two-Point SPSA (step=0.5, perturb=0.2, exact budget B)
    - Elitist (1+1)-ES (step=0.35, exact budget B)
    - All DWC checkpoints (full 3-seed + unified ablations).

Saves results atomically after each (model, benchmark) pair.
"""
import argparse
from contextlib import closing
import gc
import glob
import json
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


def iter_benchmark_candidates(benchmark, official_test_only=False):
    """Yield (qid, prompt, gold_idx, all_choice_texts) deterministically."""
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
            yield f"hellaswag_{row['ind']}", row["ctx"], g, [" " + e for e in ends]
    elif benchmark == "arc_challenge":
        pats = ["~/.cache/huggingface/hub/datasets--allenai--ai2_arc/snapshots/*/ARC-Challenge/test*.parquet"]
        if not official_test_only:
            pats = [
                "~/.cache/huggingface/hub/datasets--allenai--ai2_arc/snapshots/*/ARC-Challenge/validation*.parquet",
                *pats,
            ]
        rows = load_parquet_rows(pats)
        for row in rows:
            labels = row["choices"]["label"]
            texts = row["choices"]["text"]
            ans = row["answerKey"]
            if ans not in labels:
                continue
            g = labels.index(ans)
            prompt = f"Question: {row['question']}\nAnswer:"
            yield f"arc_{row['id']}", prompt, g, [" " + t for t in texts]
    elif benchmark == "openbookqa":
        pats = ["~/.cache/huggingface/hub/datasets--allenai--openbookqa/snapshots/*/main/test*.parquet"]
        if not official_test_only:
            pats = [
                "~/.cache/huggingface/hub/datasets--allenai--openbookqa/snapshots/*/main/validation*.parquet",
                *pats,
            ]
        rows = load_parquet_rows(pats)
        for row in rows:
            labels = row["choices"]["label"]
            texts = row["choices"]["text"]
            ans = row["answerKey"]
            if ans not in labels:
                continue
            g = labels.index(ans)
            prompt = row["question_stem"]
            yield f"obqa_{row['id']}", prompt, g, [" " + t for t in texts]
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")


@torch.no_grad()
def eval_official_b0(body, tokenizer, benchmark, checkpoints, theta_untrained, limit=None):
    """Tier 1: Batched zero-feedback (B=0) evaluation on official splits (no cherry-picking)."""
    policy_names = ["baseline", "untrained"] + list(checkpoints.keys())
    acc_lists = {k: [] for k in policy_names}
    gold_nll_lists = {k: [] for k in policy_names}
    kl_lists = {k: [] for k in policy_names}

    count = 0
    for qid, prompt, gold_idx, choice_texts in iter_benchmark_candidates(benchmark, official_test_only=True):
        if limit is not None and count >= limit:
            break
        p_ids = tokenizer.encode(prompt, add_special_tokens=True)
        if len(p_ids) < 2 or len(p_ids) > 220:
            continue
        choice_tensors = []
        valid = True
        for ct in choice_texts:
            c_ids = tokenizer.encode(prompt + ct, add_special_tokens=True)
            if len(c_ids) <= len(p_ids) or len(c_ids) > 256:
                valid = False
                break
            choice_tensors.append(torch.tensor([c_ids], device=body.device, dtype=torch.long))
        if not valid:
            continue

        count += 1
        prompt_t = torch.tensor([p_ids], device=body.device, dtype=torch.long)
        clean = body.capture(prompt_t)

        # Build batched poses: [zero (baseline), untrained, *checkpoints]
        poses = [torch.zeros(1, body.num_joints, device=body.device)]
        p_untr, _ = dwc.reflex(clean, dwc.unpack(theta_untrained), ablation="none")
        poses.append(p_untr)
        for name, (theta_c, ab_c) in checkpoints.items():
            pc, _ = dwc.reflex(clean, dwc.unpack(theta_c), ablation=ab_c)
            poses.append(pc)
        all_poses = torch.cat(poses, dim=0)  # (P, num_joints)

        # Score every choice across all P policies in one batched forward per choice
        choice_nlls = torch.stack([
            body.score(ct, len(p_ids), clean.directions, all_poses) for ct in choice_tensors
        ], dim=1)  # (P, num_choices)
        preds = choice_nlls.argmin(dim=1)  # (P,)
        correct = (preds == gold_idx).float().cpu().tolist()
        g_nlls = choice_nlls[:, gold_idx].cpu().tolist()
        kls = body.anchor_kl(clean.directions, all_poses).cpu().tolist()

        for i, pname in enumerate(policy_names):
            acc_lists[pname].append(correct[i])
            gold_nll_lists[pname].append(g_nlls[i])
            kl_lists[pname].append(kls[i])

    base_acc = acc_lists["baseline"]
    base_nll = gold_nll_lists["baseline"]
    results = {}
    for pname in policy_names:
        nll_drops = [b - x for b, x in zip(base_nll, gold_nll_lists[pname])]
        imp_frac = sum(1 for d in nll_drops if d > 0) / max(1, len(nll_drops))
        results[pname] = {
            "accuracy": sum(acc_lists[pname]) / max(1, len(acc_lists[pname])),
            "mean_gold_nll": sum(gold_nll_lists[pname]) / max(1, len(gold_nll_lists[pname])),
            "mean_nll_drop": sum(nll_drops) / max(1, len(nll_drops)),
            "improved_fraction": imp_frac,
            "anchor_kl": sum(kl_lists[pname]) / max(1, len(kl_lists[pname])),
            "acc_diff_vs_baseline_ci95": paired_bootstrap_ci(acc_lists[pname], base_acc)
            if pname != "baseline" else [0.0, 0.0, 0.0],
            "nll_drop_ci95": paired_bootstrap_ci(base_nll, gold_nll_lists[pname])
            if pname != "baseline" else [0.0, 0.0, 0.0],
        }
    return {"items": count, "results": results}


@torch.no_grad()
def select_misclassified(body, tokenizer, benchmark, limit=200, max_scan=2000):
    """Select `limit` initially misclassified problems (gold NLL >= best distractor NLL)."""
    selected = []
    scanned = 0
    for qid, prompt, gold_idx, choice_texts in iter_benchmark_candidates(benchmark, official_test_only=False):
        if len(selected) >= limit or scanned >= max_scan:
            break
        scanned += 1
        p_ids = tokenizer.encode(prompt, add_special_tokens=True)
        g_ids = tokenizer.encode(prompt + choice_texts[gold_idx], add_special_tokens=True)
        if len(g_ids) <= len(p_ids) or len(p_ids) < 2 or len(g_ids) > 256:
            continue
        gold_t = torch.tensor([g_ids], device=body.device, dtype=torch.long)
        g_nll = body.score(gold_t, len(p_ids)).item()
        best_wrong_t, best_wrong_nll = None, float("inf")
        for i, wt in enumerate(choice_texts):
            if i == gold_idx:
                continue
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
    """Tier 2: Paired scalar-feedback evaluation across all methods on `problems`."""
    per_item = {}
    rng = torch.Generator(device=body.device).manual_seed(seed)

    def push(key, vec):
        per_item.setdefault(key, []).append(vec.cpu().tolist())

    for idx, p in enumerate(problems, 1):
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
                ru = dwc.guided(body, p, clean, baseline, theta_untrained.expand(trials, -1),
                                noise[1:b], ablation="none")
                score_pose(f"untrained_B{b}", ru.best_w, ru.best_nll, ru.best_kl)
                ps, ns = dwc.spsa_search(body, p, clean, noise[:b], step=spsa_step, perturb=spsa_perturb)
                score_pose(f"spsa_B{b}", ps, ns, body.anchor_kl(clean.directions, ps))
                ph, nh = dwc.hill_climb(body, p, clean, baseline, noise[:b], hill_step)
                score_pose(f"elitist_es_B{b}", ph, nh, body.anchor_kl(clean.directions, ph))
                for name, (theta_c, ab_c) in checkpoints.items():
                    rc = dwc.guided(body, p, clean, baseline, theta_c.expand(trials, -1),
                                    noise[1:b], ablation=ab_c)
                    score_pose(f"{name}_B{b}", rc.best_w, rc.best_nll, rc.best_kl)
        if idx % 50 == 0 or idx == len(problems):
            print(f"     progress: {idx}/{len(problems)} items", flush=True)

    summary = {}
    for key, rows in per_item.items():
        t = torch.tensor(rows, dtype=torch.float64)
        summary[key] = dict(zip(KEYS, t.mean(0).tolist()))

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

    class DummyTok:
        def encode(self, s, add_special_tokens=True):
            return [1 + (ord(c) % 28) for c in s[::4][:40]]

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
        # Also smoke-test Tier 1 batched B=0 on 3 real ARC-Challenge items with DummyTok
        b0_res = eval_official_b0(
            body, DummyTok(), "arc_challenge",
            checkpoints={"dwc_full": (theta1, "none")},
            theta_untrained=theta0, limit=3,
        )
    assert res["items"] == 2
    assert b0_res["items"] == 3 and "baseline" in b0_res["results"] and "dwc_full" in b0_res["results"]
    print("eval_dwc_unified CPU smoke test PASSED (Tier 1 official B=0 + Tier 2 paired B>0).")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cpu-smoke-test", action="store_true")
    ap.add_argument("--checkpoints", nargs="+", default=[],
                    help="List of name=path pairs (e.g. seed42=results/dwc_seed42/best.pt)")
    ap.add_argument("--models", nargs="+", default=["minicpm5_1b", "qwen25_1_5b", "qwen25_3b"])
    ap.add_argument("--tier1-benchmarks", nargs="+", default=["arc_challenge", "openbookqa", "hellaswag"])
    ap.add_argument("--tier1-hellaswag-limit", type=int, default=1000)
    ap.add_argument("--tier2-benchmarks", nargs="+", default=["swag20", "hellaswag", "arc_challenge", "openbookqa"])
    ap.add_argument("--n-items", type=int, default=200)
    ap.add_argument("--trials", type=int, default=4)
    ap.add_argument("--budgets", nargs="+", type=int, default=[10, 20])
    ap.add_argument("--swag-json", type=Path, default=Path("data/swag_near_boundary_20.json"))
    ap.add_argument("--out-json", type=Path, default=Path("results/dwc_unified_two_tier.json"))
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

    out = {"checkpoints": ckpt_meta, "n_items_tier2": args.n_items, "trials": args.trials,
           "budgets": args.budgets, "tier1_official_b0": {}, "tier2_guided": {}}
    if args.out_json.is_file():
        try:
            prev = json.loads(args.out_json.read_text())
            if isinstance(prev, dict):
                out["tier1_official_b0"] = prev.get("tier1_official_b0", {})
                out["tier2_guided"] = prev.get("tier2_guided", {})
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

            # Tier 1: Official full-split B=0 evaluation
            t1_entry = out["tier1_official_b0"].setdefault(mkey, {"segments": body.num_segments, "dof": body.num_joints})
            for bench in args.tier1_benchmarks:
                if bench in t1_entry:
                    print(f"  == [Tier1 B=0 | {mkey} | {bench}] already saved ({t1_entry[bench]['items']} items), skipping", flush=True)
                    continue
                lim = args.tier1_hellaswag_limit if bench == "hellaswag" else None
                print(f"  -> [Tier1 B=0 | {mkey} | {bench}] limit={lim or 'ALL'} ...", flush=True)
                tb = time.monotonic()
                t1_entry[bench] = eval_official_b0(body, tok, bench, ckpts_dev, theta_untr, limit=lim)
                t1_entry[bench]["elapsed_sec"] = round(time.monotonic() - tb, 1)
                atomic_write_json(args.out_json, out)
                print(f"  <- [Tier1 B=0 | {mkey} | {bench}] {t1_entry[bench]['items']} items done in {t1_entry[bench]['elapsed_sec']}s", flush=True)

            # Tier 2: Paired scalar-feedback evaluation (N=200 per benchmark)
            t2_entry = out["tier2_guided"].setdefault(mkey, {"segments": body.num_segments, "dof": body.num_joints})
            for bench in args.tier2_benchmarks:
                if bench in t2_entry:
                    print(f"  == [Tier2 Guided | {mkey} | {bench}] already saved ({t2_entry[bench]['items']} items), skipping", flush=True)
                    continue
                if bench == "swag20":
                    if mkey != "minicpm5_1b":
                        continue
                    split = json.loads(args.swag_json.read_bytes())
                    probs = v3.encode_problems(split["test"], tok, device)
                    b_list = tuple(sorted(set(args.budgets) | {10, 20, 30}))
                else:
                    probs = select_misclassified(body, tok, bench, limit=args.n_items)
                    b_list = (10,) if mkey != "minicpm5_1b" else tuple(args.budgets)
                t2_ckpts = (ckpts_dev if mkey == "minicpm5_1b"
                            else {k: v for k, v in ckpts_dev.items() if not k.startswith("ab_")})
                print(f"  -> [Tier2 Guided | {mkey} | {bench}] {len(probs)} items, budgets={b_list}, ckpts={list(t2_ckpts.keys())} ...", flush=True)
                tb = time.monotonic()
                t2_entry[bench] = eval_suite_on_problems(
                    body, probs, t2_ckpts, theta_untr, budgets=b_list, trials=args.trials
                )
                t2_entry[bench]["elapsed_sec"] = round(time.monotonic() - tb, 1)
                atomic_write_json(args.out_json, out)
                print(f"  <- [Tier2 Guided | {mkey} | {bench}] done in {t2_entry[bench]['elapsed_sec']}s", flush=True)

        del model, tok, ckpts_dev
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\nAll two-tier evaluations saved to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()

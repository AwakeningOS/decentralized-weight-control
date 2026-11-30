"""Paste into the V1 Colab after loading body, test_problems and trained theta.
From a checkout: python src/spsa_baseline_compare.py --checkpoint PATH
Offline check: python src/spsa_baseline_compare.py --smoke-test

Budgets count gold queries used to choose the pose. Shared setup per problem
is prompt capture plus clean gold/wrong. Each method then gets the same two
read-only endpoint scores, including gold at SPSA's last updated center.
"""

import argparse
import json
from pathlib import Path

import torch

# The self-contained V1 notebook already defines these core functions.
if "episode_noise" not in globals():
    from knob_robot_1b_core import Body, NUM_PARAMS, Problem, encode_problems, episode_noise, rollout


BUDGETS = (10, 20, 30)
METHODS = ("SPSA", "Hill climb", "Theta")
TRIALS = 8
LIMIT = 1.5  # V1 rollout's angle bound


@torch.no_grad()
def optimize(method, body, problem, clean, theta, signs, noise, step, perturb, hill_step):
    if method == "Theta":
        return rollout(body, problem.gold, problem.cut, clean, theta.expand(len(signs), -1),
                       signs, noise).signed_w

    def loss(angles):
        return body.score(problem.gold, problem.cut, clean.directions, signs * angles)

    angles = torch.zeros_like(signs)
    if method == "SPSA":
        # Keep the center far enough inside the box for symmetric probes.
        for sample in noise[:len(noise) // 2]:
            direction = torch.where(sample >= 0, 1.0, -1.0)
            offset = perturb * direction
            center = angles.clamp(-LIMIT + perturb, LIMIT - perturb)
            slope = (loss(center + offset) - loss(center - offset)) / (2 * perturb)
            angles = (center - step * slope[:, None] * direction).clamp(-LIMIT, LIMIT)
    elif method == "Hill climb":
        current = clean.nll.expand(len(signs))
        for sample in noise:
            proposal = (angles + hill_step * sample).clamp(-LIMIT, LIMIT)
            candidate = loss(proposal)
            accept = candidate < current
            angles = torch.where(accept[:, None], proposal, angles)
            current = torch.where(accept, candidate, current)
    else:
        raise ValueError(method)
    return signs * angles


@torch.no_grad()
def compare(body, problems, theta, step=0.1, perturb=0.1, hill_step=0.1, seed=2026):
    if not (step > 0 and 0 < perturb < LIMIT and hill_step > 0):
        raise ValueError("Need positive steps and a perturbation below the angle bound")
    if theta.shape != (NUM_PARAMS,):
        raise ValueError("Expected a flat V1 theta")
    # Match core.evaluate's RNG stream separately at each horizon.
    generators = {b: torch.Generator(device=body.device).manual_seed(seed) for b in BUDGETS}
    rows = {(b, m): [] for b in BUDGETS for m in METHODS}
    for p in problems:
        clean = body.capture(p)
        initial = body.score(p.wrong, p.cut) - clean.nll
        for budget in BUDGETS:
            signs, noise = episode_noise(generators[budget], TRIALS, len(body.names), budget)
            for method in METHODS:
                pose = optimize(method, body, p, clean, theta, signs, noise, step, perturb, hill_step)
                gold = body.score(p.gold, p.cut, clean.directions, pose)
                margin = body.score(p.wrong, p.cut, clean.directions, pose) - gold
                flip = ((initial <= 0) & (margin > 0)).float().mean()
                rows[budget, method].append(torch.stack(
                    (flip, (clean.nll - gold).mean(), initial.squeeze(0), margin.mean())))
    return {key: torch.stack(values).mean(0).tolist() for key, values in rows.items()}


def run_comparison(body, problems, theta, **scales):
    if len(body.names) != 168 or len(problems) != 20:
        raise ValueError("Use the V1 MiniCPM body and its unseen 20-problem test split")
    results = compare(body, problems, theta, **scales)
    print("Search forwards per trial (shared setup and two endpoint reads excluded)")
    print("| Forwards | Optimizer | Flip rate | Mean NLL drop | Initial margin | Final margin |")
    print("|---:|---|---:|---:|---:|---:|")
    for (budget, method), (flip, drop, before, after) in results.items():
        print(f"| {budget} | {method} | {flip:.1%} | {drop:+.4f} | {before:+.4f} | {after:+.4f} |")


def smoke_test():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                                         num_hidden_layers=2, num_attention_heads=2)).cpu()
    before = [p.detach().clone() for p in model.parameters()]
    body = Body(model)
    p = Problem("fixture", 0., torch.tensor([[1, 2, 3, 4]]), torch.tensor([[1, 2, 5]]), 2)
    calls = []

    def record(module, args, kwargs):
        calls.append(kwargs["input_ids"].clone())

    handle = model.model.register_forward_pre_hook(record, with_kwargs=True)
    try:
        results = compare(body, [p], torch.randn(NUM_PARAMS) * 0.12)
        expected = [p.gold[:, :p.cut], p.gold, p.wrong]
        for budget in BUDGETS:
            for method in METHODS:
                expected.extend([p.gold.expand(TRIALS, -1)] * (budget + 1))
                expected.append(p.wrong.expand(TRIALS, -1))
                assert all(torch.isfinite(torch.tensor(results[budget, method])))
        assert len(calls) == len(expected)
        assert all(torch.equal(a, b) for a, b in zip(calls, expected))
        assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))
    finally:
        handle.remove()
        body.close()
    print("CPU smoke test passed: matched per-trial forwards, gold-only search, unchanged weights.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--step", type=float, default=0.1, help="SPSA learning rate")
    parser.add_argument("--perturb", type=float, default=0.1, help="SPSA probe radius per joint")
    parser.add_argument("--hill-step", type=float, default=0.1)
    args = parser.parse_args()
    if args.smoke_test:
        return smoke_test()
    if not args.checkpoint:
        parser.error("supply a trained V1 --checkpoint or use --smoke-test")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    data = json.loads((Path(__file__).resolve().parents[1] / "data/problems_1b_nearmiss.json").read_text())
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    print(f"Checkpoint {args.checkpoint}, stage {ckpt.get('stage', 'unspecified')}, "
          f"SPSA step {args.step}, perturb {args.perturb}, hill step {args.hill_step}")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    tokenizer = AutoTokenizer.from_pretrained(data["model_id"], revision=data["revision"])
    model = AutoModelForCausalLM.from_pretrained(data["model_id"], revision=data["revision"],
                                                  torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    body = Body(model.to("cuda"))
    try:
        problems = encode_problems(data["test"], tokenizer, body.device)
        run_comparison(body, problems, ckpt["theta"].to(body.device), step=args.step,
                       perturb=args.perturb, hill_step=args.hill_step)
    finally:
        body.close()


if __name__ == "__main__":
    if "body" in globals() and "test_problems" in globals():
        run_comparison(body, test_problems, theta)
    else:
        main()

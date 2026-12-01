"""Decentralized Weight Controller (DWC):
Prompt-conditioned orthonormal rank-3 weight perturbation basis + shared modular
local policy with depth-wise message passing and incumbent rollback.

B counts scalar-feedback queries after the shared clean baseline.
label_free_pose accepts only prompt token IDs and controller parameters;
evaluation reads target labels strictly after the weight perturbation is fixed.
Positive NLL drop indicates improvement.
"""
import argparse
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import time
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from . import dwc_depth_coupled as v3, dwc_kl_regularized as v4
else:
    import dwc_depth_coupled as v3
    import dwc_kl_regularized as v4

STREAM = Path("data/multitask_stream_3000.json")
SOURCES = ("oasst", "rewrite", "route_english", "math", "summarize",
           "sciq", "logic_procedural", "code_opencode")
PROJECTIONS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
IN_DIM, MEM_DIM, HIDDEN_DIM, OUT_DIM = 17, 8, 16, 4
FEATURE_DIM = IN_DIM + MEM_DIM
SHAPES = ((FEATURE_DIM, MEM_DIM), (1, MEM_DIM), (FEATURE_DIM, HIDDEN_DIM), (1, HIDDEN_DIM),
          (FEATURE_DIM, HIDDEN_DIM), (1, HIDDEN_DIM), (HIDDEN_DIM, OUT_DIM), (1, OUT_DIM))
SIZES = tuple(i * j for i, j in SHAPES)
NUM_PARAMS = sum(SIZES)


@torch.no_grad()
def unit(x, dim=0):
    norm = x.norm(dim=dim, keepdim=True)
    return torch.where(norm >= 1e-6, x / norm.clamp_min(1e-6), 0.)


@torch.no_grad()
def prompt_axes(x):
    x = x[-16:].float()
    mean = x.mean(0)
    v0 = unit(mean)

    def orthogonal(a, basis):
        # Reorthogonalize to suppress FP32 cancellation on near-collinear tails.
        for _ in range(2):
            for v in basis:
                a = a - v.dot(a) * v
        return unit(a)

    v1 = orthogonal(x[-1] - mean, (v0,)) if len(x) >= 2 else torch.zeros_like(mean)
    mid = len(x) // 2
    v2 = (orthogonal(x[mid:].mean(0) - x[:mid].mean(0), (v0, v1))
          if len(x) >= 3 else torch.zeros_like(mean))
    return torch.stack((v0, v1, v2), dim=1)


@dataclass
class Capture:
    directions: tuple
    static: torch.Tensor


class IntrinsicBody(v4.AnchorRegularizedProjections):
    """Three physical axes per projection. Only the returned capture owns the axes."""

    @torch.no_grad()
    def __init__(self, model):
        self.model = model.eval().requires_grad_(False)
        self.device = model.lm_head.weight.device
        self.dtype = model.lm_head.weight.dtype
        modules = [(n, m) for n, m in model.model.named_modules()
                   if isinstance(m, nn.Linear) and m is not model.lm_head]
        if not modules:
            raise ValueError("Expected internal linear projections")
        self.names = tuple(n for n, _ in modules)
        self.rank = 3
        self.num_segments = len(modules)
        self.num_joints = 3 * self.num_segments
        layers = getattr(model.model, "layers", ())
        config = getattr(model, "config", None)
        if getattr(config, "num_hidden_layers", None) is not None:
            if len(layers) != config.num_hidden_layers or len(modules) != 7 * len(layers):
                raise ValueError("Expected seven projections per transformer layer")
            for layer in layers:
                roles = [n.split(".")[-1] for n, m in layer.named_modules() if isinstance(m, nn.Linear)]
                if len(roles) != 7 or set(roles) != PROJECTIONS:
                    raise ValueError(f"Unexpected transformer projections {roles}")
        self.hidden_size = model.lm_head.in_features
        self.scales = torch.tensor([.14, .10, .07], device=self.device)
        self.denoms = [torch.linalg.vector_norm(m.weight, dtype=torch.float32)
                       / math.sqrt(m.out_features) + 1e-6 for _, m in modules]
        self._entries = self._pose = None
        self._residuals = {}
        self._handles = []
        for index, layer in enumerate(layers):
            self._handles.append(layer.register_forward_pre_hook(self._residual(index), with_kwargs=True))
        for index, (name, module) in enumerate(modules):
            parts = name.split(".")
            layer_id = int(parts[1]) if len(parts) > 1 and parts[0] == "layers" and parts[1].isdigit() else None
            self._handles.append(module.register_forward_hook(self._intrinsic_hook(index, layer_id)))

    def _residual(self, index):
        def hook(module, args, kwargs):
            if self._entries is not None:
                x = args[0] if args else kwargs["hidden_states"]
                self._residuals[index] = x[0, -16:].float().mean(0)
        return hook

    def _intrinsic_hook(self, index, layer_id):
        name = self.names[index]
        attn = any(k in name for k in ("attn", "q_proj", "k_proj", "v_proj", "o_proj"))
        role = (1 if "o_proj" in name or "down_proj" in name else
                -1 if "q_proj" in name or "gate_proj" in name else 0)
        depth = 2 * index / max(1, self.num_segments - 1) - 1

        @torch.no_grad()
        def hook(module, args, output):
            if self._entries is not None:
                x = args[0][0, -16:].float()
                v = prompt_axes(x)
                y = module.weight.float() @ v
                norms = y.norm(dim=0)
                u = unit(y)
                residual = self._residuals.get(layer_id)
                cosine = ((unit(residual) @ u).clamp(-1, 1)
                          if residual is not None and module.out_features == self.hidden_size
                          else torch.zeros_like(norms))
                static = torch.stack((torch.full_like(norms, depth),
                                      torch.full_like(norms, 1 if attn else -1),
                                      torch.full_like(norms, role), self.scales.new_tensor([-1, 0, 1]),
                                      (x @ v).square().mean(0).sqrt(), norms / self.denoms[index],
                                      cosine), dim=1)
                self._entries[index] = ((v * (self.scales * norms)).to(args[0].dtype).contiguous(),
                                        u.T.to(output.dtype).contiguous(), static)
            elif self._pose is not None:
                directions, poses = self._pose
                v_scaled, u_t = directions[index]
                return output + (((args[0] @ v_scaled) * poses[:, index, None, :]) @ u_t)
        return hook

    @torch.no_grad()
    def capture(self, prompt_ids):
        if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1 or not prompt_ids.shape[1]:
            raise ValueError("Expected one nonempty tokenized prompt")
        clean, _ = self.capture_with(lambda: self.model.model(input_ids=prompt_ids, use_cache=False))
        return clean

    @torch.no_grad()
    def capture_with(self, forward):
        """Collect the legacy features during a caller-owned clean prompt forward."""
        entries = [None] * self.num_segments
        self._entries = entries
        try:
            result = forward()
        finally:
            self._entries = None
            self._residuals.clear()
        if any(e is None for e in entries):
            raise RuntimeError("Prompt missed an internal projection")
        static = torch.cat([e[2] for e in entries])
        values = static[:, 4:6]
        static[:, 4:6] = ((values - values.mean(0)) /
                          values.std(0, unbiased=False).clamp_min(1e-6)).clamp(-3, 3)
        return Capture(tuple(e[:2] for e in entries), static), result

    @torch.no_grad()
    def label_free_pose(self, prompt_ids, theta):
        return reflex(self.capture(prompt_ids), unpack(theta))[0]

    @torch.no_grad()
    def score(self, ids, cut, directions=None, signed_w=None):
        """One backbone query, with bounded vocabulary-logit scratch space."""
        if signed_w is not None:
            self._pose = directions, signed_w.to(self.dtype).reshape(-1, self.num_segments, 3)
            ids = ids.expand(len(signed_w), -1)
        try:
            hidden = self.model.model(input_ids=ids, use_cache=False).last_hidden_state
            tail = hidden[:, cut - 1:-1]
            losses = tail.new_zeros(len(ids), dtype=torch.float32)
            width = max(1, 256 // len(ids))
            for start in range(0, tail.size(1), width):
                logits = self.model.lm_head(tail[:, start:start + width]).float()
                target = ids[:, cut + start:cut + start + width]
                losses += F.cross_entropy(logits.flatten(0, 1), target.reshape(-1),
                                          reduction="none").reshape_as(target).sum(1)
            return losses / tail.size(1)
        finally:
            self._pose = None


@torch.no_grad()
def unpack(theta):
    blocks = theta.reshape(-1, NUM_PARAMS).split(SIZES, dim=1)
    return tuple(b.reshape(-1, *s) for b, s in zip(blocks, SHAPES))


@torch.no_grad()
def controller(obs, h, weights):
    wm, bm, wu, bu, wv, bv, wo, bo = weights
    feat = torch.cat((obs, h), -1)
    h = (torch.bmm(feat, wm) + bm).tanh()
    gated = (torch.bmm(feat, wu) + bu).tanh() * (torch.bmm(feat, wv) + bv).tanh()
    drift, sigma, pull, gear = (torch.bmm(gated, wo) + bo).unbind(-1)
    return h, .35 * drift.tanh(), .02 + .50 * sigma.sigmoid(), (pull + 2).sigmoid(), (.8 * gear.tanh()).exp()


ABLATIONS = ("none", "no-coupling", "no-local-features", "no-rollback")


@torch.no_grad()
def reflex(clean, weights, ablation="none"):
    static = clean.static.expand(len(weights[0]), -1, -1)
    if ablation == "no-local-features":
        static = torch.zeros_like(static)
    shape = static.shape[:2]
    obs = torch.cat((static, static.new_zeros(*shape, 10)), -1)
    h, drift, _, _, gear = controller(obs, static.new_zeros(*shape, MEM_DIM), weights)
    return (gear * drift).clamp(-2, 2), h


@dataclass
class Search:
    best_w: torch.Tensor
    best_nll: torch.Tensor
    first_nll: torch.Tensor
    first_kl: torch.Tensor
    best_kl: torch.Tensor


@torch.no_grad()
def guided(body, p, clean, baseline, theta, noise, ablation="none"):
    """noise contains exactly B-1 samples. Retain clean when all proposals lose (unless no-rollback)."""
    weights = unpack(theta)
    w, h = reflex(clean, weights, ablation=ablation)
    best = torch.zeros_like(w)
    best_nll = dist = baseline.expand(len(w))
    prev_dw = w
    first_kl = body.anchor_kl(clean.directions, w)
    static = clean.static.expand(len(w), -1, -1)
    if ablation == "no-local-features":
        static = torch.zeros_like(static)
    for step in range(len(noise) + 1):
        if step:
            def broadcast(s):
                return s[:, None].expand_as(w)

            if ablation == "no-coupling":
                wave = [torch.zeros_like(w)] * 3
            else:
                moves = prev_dw.reshape(len(w), -1, 3).abs().mean(-1)
                pulses = h[:, :, 0].reshape(len(w), -1, 3).mean(-1)
                wave = [s.repeat_interleave(3, -1) for s in
                        (F.pad(moves[:, :-1], (1, 0)), F.pad(pulses[:, :-1], (1, 0)),
                         F.pad(moves[:, 1:], (0, 1)))]
            if ablation == "no-rollback":
                best_feat = torch.zeros_like(w)
                diff_best = torch.zeros_like(w)
                gap_best = torch.zeros_like(w)
            else:
                best_feat = best * .5
                diff_best = w - best
                gap_best = broadcast(((dist - best_nll) * 10).clamp(0, 2))
            dynamic = torch.stack((best_feat, diff_best, prev_dw, broadcast((delta * 10).clamp(-2, 2)),
                                   gap_best,
                                   torch.full_like(w, -1 + 2 * step / len(noise)),
                                   broadcast((first_kl * 5).clamp(0, 4)), *wave), -1)
            h, drift, sigma, pull, gear = controller(torch.cat((static, dynamic), -1), h, weights)
            if ablation == "no-rollback":
                new = (w + gear * drift + sigma * noise[step - 1]).clamp(-2.5, 2.5)
            else:
                new = ((1 - pull) * w + pull * best + gear * drift + sigma * noise[step - 1]).clamp(-2.5, 2.5)
            prev_dw, w = new - w, new
        nll = body.score(p.gold, p.cut, clean.directions, w)
        if step == 0:
            first_nll = nll
        delta, dist = dist - nll, nll
        accept = nll < best_nll
        best = torch.where(accept[:, None], w, best)
        best_nll = torch.where(accept, nll, best_nll)
    if ablation == "no-rollback":
        return Search(w, nll, first_nll, first_kl, body.anchor_kl(clean.directions, w))
    return Search(best, best_nll, first_nll, first_kl, body.anchor_kl(clean.directions, best))


@torch.no_grad()
def spsa_search(body, p, clean, noise, step=0.5, perturb=0.2):
    """Matched-budget two-point SPSA in the exact same rank-3 subspace (B = len(noise) queries)."""
    w = torch.zeros_like(noise[0])
    pairs = len(noise) // 2
    for i in range(pairs):
        d = torch.where(noise[2 * i] >= 0, 1.0, -1.0)
        lp = body.score(p.gold, p.cut, clean.directions, (w + perturb * d).clamp(-2.5, 2.5))
        lm = body.score(p.gold, p.cut, clean.directions, (w - perturb * d).clamp(-2.5, 2.5))
        grad_scale = ((lp - lm) / (2.0 * perturb))[:, None]
        w = (w - step * grad_scale * d).clamp(-2.5, 2.5)
    final_nll = body.score(p.gold, p.cut, clean.directions, w)
    return w, final_nll


@torch.no_grad()
def hill_climb(body, p, clean, baseline, noise, radius):
    best = torch.zeros_like(noise[0])
    best_nll = baseline.expand(len(best))
    for sample in noise:
        proposal = (best + radius * sample).clamp(-2.5, 2.5)
        candidate = body.score(p.gold, p.cut, clean.directions, proposal)
        accept = candidate < best_nll
        best = torch.where(accept[:, None], proposal, best)
        best_nll = torch.where(accept, candidate, best_nll)
    return best, best_nll


def problem(row, device):
    ex = row["example"]
    if not 1 <= ex["cut"] < len(ex["ids"]):
        raise ValueError(f"Invalid continuation boundary for {ex['id']}")
    return SimpleNamespace(gold=torch.tensor([ex["ids"]], device=device, dtype=torch.long),
                           cut=ex["cut"])


def training_rows(data, count, seed, sources=SOURCES):
    """Seeded round robin, without replacement or train/holdout ID overlap."""
    held = {r["example"]["id"] for r in data["holdout"]}
    banks = defaultdict(list)
    seen = set()
    for row in data["train"]:
        if row["name"] not in sources:
            continue
        key = row["example"]["id"]
        if key in held:
            raise ValueError(f"Train/holdout overlap at {key}")
        if key not in seen:
            banks[row["name"]].append(row)
            seen.add(key)
    if set(banks) != set(sources):
        raise ValueError(f"Missing training sources {set(sources) - set(banks)}")
    rng = random.Random(seed)
    base_banks = {k: list(v) for k, v in banks.items()}
    epochs = {k: 0 for k in sources}
    for bank in banks.values():
        rng.shuffle(bank)
    rows = []
    for i in range(count):
        name = sources[i % len(sources)]
        if not banks[name]:
            epochs[name] += 1
            refill = list(base_banks[name])
            random.Random(f"{seed}:{name}:{epochs[name]}").shuffle(refill)
            banks[name] = refill
        rows.append(banks[name].pop())
    return rows


@torch.no_grad()
def es_generation(body, rows, theta, adam, rng, args):
    eps = torch.randn(args.pop_pairs, NUM_PARAMS, device=body.device, generator=rng)
    candidates = torch.cat((theta + args.sigma * eps, theta - args.sigma * eps))
    reward = theta.new_zeros(len(candidates))
    for row in rows:
        p = problem(row, body.device)
        clean = body.capture(p.gold[:, :p.cut])
        baseline = body.score(p.gold, p.cut)
        w1_sq = reflex(clean, unpack(candidates), ablation=args.ablate)[0].square().mean(1)
        paired = torch.randn(args.steps - 1, args.pop_pairs, body.num_joints,
                             generator=rng, device=body.device)
        result = guided(body, p, clean, baseline, candidates, torch.cat((paired, paired), 1),
                        ablation=args.ablate)
        reward += (args.reflex_weight * (baseline - result.first_nll)
                   + args.guided_weight * (baseline - result.best_nll)
                   - args.pain_weight * (result.first_kl + 0.5 * result.best_kl)
                   - 0.005 * w1_sq)
    reward /= len(rows)
    if not torch.isfinite(reward).all():
        raise ValueError("Non-finite ES reward")
    pos, neg = v3.centered_ranks(reward).chunk(2)
    # Adam minimizes. Supply the negative antithetic gradient estimate + L2 weight decay.
    theta.grad = -((pos - neg) @ eps) / (2 * args.pop_pairs * args.sigma) + 0.005 * theta
    adam.step()
    adam.zero_grad(set_to_none=True)
    return reward.mean().item()


@torch.no_grad()
def evaluate(body, theta, holdout, swag, budgets, args):
    held_metrics = []
    held_b10 = []
    total_drop = theta.new_zeros(())
    tokens = 0
    hold_rng = torch.Generator(device=body.device).manual_seed(args.seed + 99)
    for idx, row in enumerate(holdout):
        p = problem(row, body.device)
        clean = body.capture(p.gold[:, :p.cut])
        pose, _ = reflex(clean, unpack(theta), ablation=args.ablate)
        base = body.score(p.gold, p.cut)
        drop = base - body.score(p.gold, p.cut, clean.directions, pose)
        kl = body.anchor_kl(clean.directions, pose)
        size = p.gold.shape[1] - p.cut
        total_drop += drop[0] * size
        tokens += size
        held_metrics.append(torch.stack((drop[0], (drop[0] > 0).float(), kl[0])))
        if idx < min(16, len(holdout)):
            h_noise = torch.randn(9, 2, body.num_joints, device=body.device, generator=hold_rng)
            g_res = guided(body, p, clean, base, theta.expand(2, -1), h_noise, ablation=args.ablate)
            held_b10.append(torch.stack(((base - g_res.best_nll).mean(), g_res.best_kl.mean())))
    held_mean = torch.stack(held_metrics).mean(0).tolist()
    hold = dict(zip(("nll_drop", "improved_fraction", "anchor_kl"), held_mean))
    hold.update(items=len(holdout), token_mean_nll_drop=(total_drop / tokens).item())
    b10_mean = torch.stack(held_b10).mean(0).tolist()
    hold_b10 = dict(nll_drop=b10_mean[0], anchor_kl=b10_mean[1], items=len(held_b10))
    metrics = defaultdict(list)
    rng = torch.Generator(device=body.device).manual_seed(args.seed + 1)
    for p in swag:
        clean = body.capture(p.gold[:, :p.cut])
        pose, _ = reflex(clean, unpack(theta), ablation=args.ablate)
        baseline = body.score(p.gold, p.cut)
        init_margin = body.score(p.wrong, p.cut) - baseline

        def record(key, pose, nll, kl):
            margin = body.score(p.wrong, p.cut, clean.directions, pose) - nll
            drop = baseline - nll
            flip = (init_margin <= 0) & (margin > 0)
            metrics[key].append(torch.stack((flip.float().mean(), drop.mean(), (drop > 0).float().mean(),
                                             init_margin.mean(), margin.mean(), kl.mean())))

        record("label_free_B0", pose, body.score(p.gold, p.cut, clean.directions, pose),
               body.anchor_kl(clean.directions, pose))
        # Fixed bank across horizons and checkpoints for paired comparisons.
        noise = torch.randn(30, args.trials, body.num_joints, device=body.device, generator=rng)
        for b in budgets:
            result = guided(body, p, clean, baseline, theta.expand(args.trials, -1), noise[1:b],
                            ablation=args.ablate)
            record(f"guided_B{b}", result.best_w, result.best_nll, result.best_kl)
            pose, nll = hill_climb(body, p, clean, baseline, noise[:b], args.hill_step)
            record(f"hill_B{b}", pose, nll, body.anchor_kl(clean.directions, pose))
    keys = ("flip_rate", "nll_drop", "improved_fraction", "initial_margin", "final_margin", "anchor_kl")
    return dict(holdout_B0=hold, holdout_B10=hold_b10, swag_items=len(swag), trials=args.trials,
                hill_step=args.hill_step,
                swag={k: dict(zip(keys, torch.stack(values).mean(0).tolist()))
                      for k, values in metrics.items()})


@torch.no_grad()
def train(body, data, swag, args):
    rows = training_rows(data, args.generations * args.problems_per_gen, args.seed)
    holdout = random.Random(args.seed + 1).sample(data["holdout"], args.holdout_items)
    rng = torch.Generator(device=body.device).manual_seed(args.seed)
    theta = torch.randn(NUM_PARAMS, device=body.device, generator=rng) * .10
    for bias in unpack(theta)[1::2]:
        bias.zero_()
    adam = torch.optim.Adam([theta], lr=args.lr)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_score = -math.inf
    start_gen = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        theta.copy_(ckpt["theta"].reshape(NUM_PARAMS).to(body.device))
        start_gen = int(ckpt["generation"])
        best_score = float(ckpt.get("best_score", ckpt.get("selection_score", -math.inf)))
        if "adam" in ckpt:
            adam.load_state_dict(ckpt["adam"])
            for state in adam.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.to(body.device)
        rng.manual_seed(args.seed + start_gen * 9973)
        if start_gen >= args.generations:
            raise ValueError(f"--generations ({args.generations}) must exceed resumed generation ({start_gen})")
    first_iter = start_gen + 1 if args.resume else 0
    for gen in range(first_iter, args.generations + 1):
        if gen:
            t0 = time.monotonic()
            start = (gen - 1) * args.problems_per_gen
            reward = es_generation(body, rows[start:start + args.problems_per_gen], theta, adam, rng, args)
            dt = time.monotonic() - t0
            print(f"generation={gen}/{args.generations} ({dt:.2f}s/gen) mean_reward={reward:+.6f}", flush=True)
        if gen % args.eval_every and gen != args.generations:
            continue
        budgets = (10, 20, 30) if gen == args.generations else (10,)
        report = evaluate(body, theta, holdout, swag, budgets, args)
        # Select on the training-data holdout.
        score = (report["holdout_B0"]["nll_drop"]
                 + 0.5 * report["holdout_B10"]["nll_drop"]
                 - 0.5 * report["holdout_B0"]["anchor_kl"])
        best_next = max(best_score, score)
        print(json.dumps(dict(generation=gen, selection_score=score, **report), allow_nan=False), flush=True)
        adam_cpu = {
            "state": {k: {sk: (sv.cpu() if isinstance(sv, torch.Tensor) else sv) for sk, sv in v.items()}
                      for k, v in adam.state_dict()["state"].items()},
            "param_groups": adam.state_dict()["param_groups"],
        }
        payload = dict(theta=theta.cpu(), adam=adam_cpu, generation=gen, selection_score=score,
                       best_score=best_next, ablation=args.ablate, evaluation=report,
                       sources=SOURCES, revision=v4.REVISION,
                       settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
        if score > best_score:
            torch.save(payload, args.out_dir / "best.pt")
            best_score = score
        if gen == args.generations:
            torch.save(payload, args.out_dir / "final.pt")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cpu-smoke-test", action="store_true")
    ap.add_argument("--stream-json", type=Path, default=STREAM)
    ap.add_argument("--swag-json", type=Path, default=v4.DATA_DIR / "swag_near_boundary_20.json")
    ap.add_argument("--out-dir", type=Path, default=Path("results/dwc_v1"))
    ap.add_argument("--resume", type=Path, help="Resume seamlessly from best.pt or final.pt")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--generations", type=int, default=250)
    ap.add_argument("--problems-per-gen", type=int, default=4)
    ap.add_argument("--pop-pairs", type=int, default=16)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--holdout-items", type=int, default=64)
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--hill-step", type=float, default=.35)
    ap.add_argument("--reflex-weight", type=float, default=1.5)
    ap.add_argument("--guided-weight", type=float, default=1.)
    ap.add_argument("--pain-weight", type=float, default=.5)
    ap.add_argument("--lr", type=float, default=.02)
    ap.add_argument("--sigma", type=float, default=.05)
    ap.add_argument("--ablate", choices=ABLATIONS, default="none",
                    help="Unified ablation mode on identical 504-DoF subspace and data.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    if min(args.generations, args.problems_per_gen, args.pop_pairs, args.steps,
           args.eval_every, args.holdout_items, args.trials) < 1:
        ap.error("Counts and budgets must be positive")
    if any(not math.isfinite(x) or x <= 0 for x in (args.lr, args.sigma, args.hill_step)):
        ap.error("LR, ES sigma, and hill step must be finite and positive")
    return args


@torch.no_grad()
def cpu_smoke_test():
    from tempfile import TemporaryDirectory

    class Backbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(32, 12)
            self.layers = nn.ModuleList(nn.Sequential(nn.Linear(12, 16), nn.Tanh(), nn.Linear(16, 12))
                                        for _ in range(2))
            self.visits = []

        def forward(self, input_ids, use_cache=False):
            assert input_ids.device.type == "cpu" and not torch.is_grad_enabled()
            self.visits.append(input_ids.clone())
            x = self.embed(input_ids)
            for layer in self.layers:
                x = x + layer(x.cumsum(1) / torch.arange(1, x.shape[1] + 1)[:, None])
            return SimpleNamespace(last_hidden_state=x)

    torch.set_num_threads(1)
    torch.default_generator.manual_seed(21)
    model = nn.Module()
    model.model, model.lm_head = Backbone(), nn.Linear(12, 32)
    before = [w.clone() for w in model.parameters()]
    for length in (1, 2, 3, 16, 19):
        x = torch.randn(length, 12)
        v = prompt_axes(x)
        gram = v.T @ v
        assert torch.equal(v, prompt_axes(x))
        assert (gram - torch.diag(gram.diag())).abs().max() < 1e-5
        assert torch.allclose(gram.diag(), (torch.arange(3) < min(length, 3)).float(), atol=1e-5)
    assert not prompt_axes(torch.zeros(4, 12)).any()

    p = v3.Problem("test", 0., torch.tensor([[1, 3, 2, 4, 5, 6]]),
                   torch.tensor([[1, 3, 2, 4, 7, 8]]), 4)
    alt = v3.Problem("changed", 0., torch.cat((p.gold[:, :4], torch.tensor([[17, 18]])), 1),
                     torch.cat((p.wrong[:, :4], torch.tensor([[19, 20]])), 1), 4)
    theta = torch.randn(NUM_PARAMS) * .2
    assert NUM_PARAMS == 1108
    with closing(IntrinsicBody(model)) as body:
        body.prepare_anchors([list(range(2, 11)), list(range(15, 23))])
        model.model.visits.clear()
        state = torch.get_rng_state()
        poses = [body.label_free_pose(q.gold[:, :q.cut], theta) for q in (p, alt)]
        assert torch.equal(poses[0], poses[1]) and torch.equal(torch.get_rng_state(), state)
        assert len(model.model.visits) == 2 and all(torch.equal(v, p.gold[:, :4]) for v in model.model.visits)
        clean = body.capture(p.gold[:, :4])
        again = body.capture(alt.gold[:, :4])
        assert torch.equal(clean.static, again.static)
        for a, b in zip(clean.directions, again.directions):
            assert all(torch.equal(x, y) for x, y in zip(a, b))
        assert clean.static.shape == (12, 7) and clean.static[3:6, 6].abs().max() > 0
        zero = torch.zeros(1, body.num_joints)
        assert body.anchor_kl(clean.directions, zero).item() == 0.
        assert body.anchor_kl(clean.directions, zero + 1.).item() > 0
        baseline = body.score(p.gold, p.cut)
        noise = torch.randn(10, 2, body.num_joints)
        for method in ("guided", "hill"):
            model.model.visits.clear()
            if method == "guided":
                result = guided(body, p, clean, baseline, theta.expand(2, -1), noise[1:])
                pose, nll = result.best_w, result.best_nll
            else:
                pose, nll = hill_climb(body, p, clean, baseline, noise, .35)
            gold_reads = sum(torch.equal(ids, p.gold.expand(2, -1)) for ids in model.model.visits)
            assert gold_reads == 10 and (nll <= baseline).all()
            assert torch.allclose(body.score(p.gold, p.cut, clean.directions, pose), nll, atol=1e-6)
        rows = [dict(name=s, example=dict(id=s, ids=[i + 1, 3, 2, 4, 5, 6], cut=4))
                for i, s in enumerate(SOURCES)]
        held = dict(name="wiki", example=dict(id="held", ids=[21, 2, 3, 4, 7, 8], cut=4))
        data = dict(train=rows + [dict(held, name="mmlu")], holdout=[held])
        assert training_rows(data, 8, 42) == rows
        with TemporaryDirectory() as tmp:
            args = parse_args(["--generations", "2", "--pop-pairs", "2", "--steps", "3",
                               "--holdout-items", "1", "--trials", "2", "--out-dir", tmp])
            train(body, data, [p], args)
            final = torch.load(Path(tmp) / "final.pt", weights_only=True)
            best = torch.load(Path(tmp) / "best.pt", weights_only=True)
            assert final["generation"] == 2 and torch.isfinite(final["theta"]).all()
            initial_rng = torch.Generator().manual_seed(args.seed)
            initial = torch.randn(NUM_PARAMS, generator=initial_rng) * .10
            for bias in unpack(initial)[1::2]:
                bias.zero_()
            assert not torch.equal(final["theta"], initial)
            assert best["selection_score"] >= final["selection_score"]
            assert "hill_B30" in final["evaluation"]["swag"]
            resumed_args = parse_args(["--generations", "3", "--pop-pairs", "2", "--steps", "3",
                                       "--holdout-items", "1", "--trials", "2", "--out-dir", tmp,
                                       "--resume", str(Path(tmp) / "final.pt")])
            train(body, data, [p], resumed_args)
            resumed = torch.load(Path(tmp) / "final.pt", weights_only=True)
            assert resumed["generation"] == 3 and not torch.equal(resumed["theta"], final["theta"])
            assert resumed["ablation"] == "none"
        # Verify all 3 ablations + matched-budget Two-Point SPSA
        for ab in ("no-coupling", "no-local-features", "no-rollback"):
            r_ab = guided(body, p, clean, baseline, theta.expand(2, -1), noise[1:], ablation=ab)
            assert torch.isfinite(r_ab.best_nll).all() and torch.isfinite(r_ab.best_w).all()
        pose_spsa, nll_spsa = spsa_search(body, p, clean, noise)
        assert torch.allclose(body.score(p.gold, p.cut, clean.directions, pose_spsa), nll_spsa, atol=1e-6)
    assert all(torch.equal(w, original) for w, original in zip(model.parameters(), before))
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())
    print("CPU smoke test passed: deterministic axes and reflex, 10/10 gold queries, anchor KL, "
          "frozen weights, and two ES generations.")


@torch.no_grad()
def main():
    args = parse_args()
    if args.cpu_smoke_test:
        return cpu_smoke_test()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from huggingface_hub import hf_hub_download

    model_id = "openbmb/MiniCPM5-1B-Base"
    source = v4.SNAPSHOT if v4.SNAPSHOT.is_dir() else model_id
    tokenizer_file = (source / "tokenizer.json" if isinstance(source, Path) else
                      Path(hf_hub_download(model_id, "tokenizer.json", revision=v4.REVISION)))
    data = json.loads(args.stream_json.read_bytes())
    if hashlib.sha256(tokenizer_file.read_bytes()).hexdigest() != data["tokenizer_sha256"]:
        raise ValueError("Training tokenizer hash differs from the pinned model")
    split = json.loads(args.swag_json.read_bytes())
    test = split["test"]
    if (split["model_id"] != model_id or split["revision"] != v4.REVISION or len(test) != 20
            or any(p["task"] != "swag_confirmation" for p in test)):
        raise ValueError("Expected the pinned 20-item SWAG confirmation split")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    tokenizer = AutoTokenizer.from_pretrained(source, revision=v4.REVISION)
    model = AutoModelForCausalLM.from_pretrained(source, revision=v4.REVISION, attn_implementation="sdpa",
                                                 dtype=torch.bfloat16 if device.type == "cuda"
                                                 else torch.float32).to(device)
    with closing(IntrinsicBody(model)) as body:
        if body.num_joints != 504:
            raise ValueError("Expected 168 MiniCPM projections and 504 joints")
        body.prepare_anchors([tokenizer.encode(s, add_special_tokens=True) for s in v4.ANCHORS])
        train(body, data, v3.encode_problems(test, tokenizer, device), args)


if __name__ == "__main__":
    main()

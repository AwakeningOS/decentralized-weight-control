"""DWC Ablation: Depth-Coupled Controller with Anchor-KL Regularization.
Trains a shared local controller using antithetic Evolution Strategies (ES).
"""
import argparse
import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from . import dwc_depth_coupled as v3
else:
    import dwc_depth_coupled as v3


ANCHORS = (
    "When water freezes in a shallow pond, the surface begins to",
    "After reading the letter twice, the young musician decided to",
)
REVISION = "777abd79fbb0d0d60c7c7b6d69d3f2c904b2f987"
SNAPSHOT = Path(os.environ.get("DWC_MINICPM_DIR", Path.home() / ".cache/huggingface/hub"
                               / "models--openbmb--MiniCPM5-1B-Base/snapshots" / REVISION))
DATA_DIR = Path(__file__).resolve().parents[1] / "data"

IN_DIM, MEM_DIM, HIDDEN_DIM = 11, 6, 14
FEATURE_DIM = IN_DIM + MEM_DIM
SHAPES = (
    (FEATURE_DIM, MEM_DIM), (1, MEM_DIM),
    (FEATURE_DIM, HIDDEN_DIM), (1, HIDDEN_DIM),
    (FEATURE_DIM, HIDDEN_DIM), (1, HIDDEN_DIM),
    (HIDDEN_DIM, 3), (1, 3),
)
SIZES = tuple(rows * cols for rows, cols in SHAPES)
NUM_PARAMS = sum(SIZES)


def unpack(theta_pop):
    return tuple(block.reshape(-1, *shape)
                 for block, shape in zip(theta_pop.split(SIZES, dim=1), SHAPES))


class AnchorRegularizedProjections(v3.DepthCoupledProjections):
    """Use the target prompt's axes and candidate pose on independent anchor text."""

    @torch.no_grad()
    def prepare_anchors(self, token_rows):
        if not token_rows or any(len(row) < 8 for row in token_rows):
            raise ValueError("Each anchor must contain at least eight tokens")
        rows = [torch.as_tensor(row, device=self.device, dtype=torch.long) for row in token_rows]
        # Right padding follows all scored positions and is invisible to causal attention.
        self.anchor_ids = nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=0)
        self.anchor_rows = torch.arange(len(rows), device=self.device)[:, None]
        lengths = torch.tensor([len(row) for row in rows], device=self.device)
        self.anchor_positions = lengths[:, None] + torch.arange(-8, 0, device=self.device)
        self.clean_logp = self._anchor_logp()
        self.clean_prob = self.clean_logp.exp()

    def _anchor_logp(self, directions=None, poses=None):
        count = 1 if poses is None else len(poses)
        ids = self.anchor_ids.repeat(count, 1)
        if poses is not None:
            expanded = poses.to(self.dtype).repeat_interleave(len(self.anchor_ids), dim=0)
            self._pose = directions, expanded.reshape(-1, self.num_segments, self.rank)
        try:
            hidden = self.model.model(input_ids=ids, use_cache=False).last_hidden_state
            hidden = hidden.reshape(count, *self.anchor_ids.shape, -1)
            tail = hidden[:, self.anchor_rows, self.anchor_positions]
            return self.model.lm_head(tail).float().log_softmax(-1)
        finally:
            self._pose = None

    @torch.no_grad()
    def anchor_kl(self, directions, poses):
        values = []
        for chunk in poses.split(4):
            current = self._anchor_logp(directions, chunk)
            kl = (self.clean_prob * (self.clean_logp - current)).sum(-1).mean((1, 2))
            values.append(kl.clamp_min(0))
        return torch.cat(values)


@dataclass
class Rollout:
    reward: torch.Tensor
    drop: torch.Tensor
    final_nll: torch.Tensor
    signed_w: torch.Tensor
    mean_gear: torch.Tensor
    mean_anchor_kl: torch.Tensor
    max_anchor_kl: torch.Tensor


@torch.no_grad()
def rollout(body, gold, cut, clean, theta_pop, signs, noise, cfg):
    steps_total = noise.shape[0]
    if steps_total == 0:
        raise ValueError("Episode needs at least one step")
    pop, joints = signs.shape
    segs, rank = body.num_segments, body.rank
    weights = unpack(theta_pop)

    w = clean.activity.new_zeros(pop, joints)
    prev_dw = torch.zeros_like(w)
    h = w.new_zeros(pop, joints, MEM_DIM)
    activity = clean.activity.expand_as(w)
    tier = body.tier_labels.expand_as(w)

    dist = clean.nll.expand(pop)
    delta = torch.zeros_like(dist)
    best_drop = torch.full_like(dist, -torch.inf)
    latest_kl = torch.zeros_like(dist)
    kl_sum = torch.zeros_like(dist)
    peak_kl = torch.zeros_like(dist)
    measurements = 0
    cumulative_effort = torch.zeros_like(dist)
    gear_sum = torch.zeros_like(dist)

    for step_idx, step_noise in enumerate(noise.unbind(dim=0)):
        # Messages between adjacent modules in projection order.
        seg_move = prev_dw.view(pop, segs, rank).abs().mean(dim=-1)  # [pop, segs]
        seg_pulse = h[:, :, 0].view(pop, segs, rank).mean(dim=-1)    # [pop, segs]

        prev_seg_move = F.pad(seg_move[:, :-1], (1, 0)).unsqueeze(-1).expand(pop, segs, rank).reshape(pop, joints)
        next_seg_move = F.pad(seg_move[:, 1:], (0, 1)).unsqueeze(-1).expand(pop, segs, rank).reshape(pop, joints)
        prev_seg_pulse = F.pad(seg_pulse[:, :-1], (1, 0)).unsqueeze(-1).expand(pop, segs, rank).reshape(pop, joints)

        phase_val = -1.0 + 2.0 * (step_idx / max(steps_total - 1, 1))
        phase = w.new_full((pop, joints), phase_val)

        obs = torch.stack(
            (
                w * 0.5,
                prev_dw,
                activity,
                tier,
                (delta * 10.0).clamp(-2.0, 2.0)[:, None].expand_as(w),
                (dist.clamp(0.0, 6.0) / 3.0)[:, None].expand_as(w),
                phase,
                prev_seg_move,
                prev_seg_pulse,
                next_seg_move,
                (latest_kl * 5.0).clamp(0.0, 4.0)[:, None].expand_as(w),
            ),
            dim=-1,
        )  # [pop, joints, 11]

        h, dw, gear = v3.controller(obs, h, weights, step_noise)
        new_w = (w + dw).clamp(-3.0, 3.0)
        prev_dw = new_w - w
        w = new_w
        signed_w = signs * w

        new_nll = body.score(gold, cut, clean.directions, signed_w)
        delta = dist - new_nll
        dist = new_nll
        best_drop = torch.maximum(best_drop, clean.nll - dist)
        step = step_idx + 1
        if step == steps_total or (cfg.kl_every and step % cfg.kl_every == 0):
            latest_kl = body.anchor_kl(clean.directions, signed_w)
            kl_sum += latest_kl
            peak_kl = torch.maximum(peak_kl, latest_kl)
            measurements += 1
        cumulative_effort += prev_dw.abs().mean(dim=1)
        gear_sum += gear.mean(dim=1)

    drop = clean.nll - dist
    mean_kl = kl_sum / measurements
    reward = (drop + 0.35 * best_drop - cfg.pain_weight * mean_kl
              - cfg.peak_pain_weight * peak_kl - 0.025 * cumulative_effort / steps_total)
    return Rollout(reward, drop, dist, signed_w, gear_sum / steps_total, mean_kl, peak_kl)


@torch.no_grad()
def assess(body, problem, clean, theta, cfg, generator, init_wrong=None):
    signs, noise = v3.episode_noise(generator, cfg.trials, body.num_joints, cfg.steps)
    result = rollout(
        body, problem.gold, problem.cut, clean, theta.expand(cfg.trials, -1), signs, noise, cfg
    )
    if init_wrong is None:
        init_wrong = body.score(problem.wrong, problem.cut)
    init_margin = init_wrong - clean.nll
    final_wrong = body.score(problem.wrong, problem.cut, clean.directions, result.signed_w)
    final_margin = final_wrong - result.final_nll
    flipped = (init_margin <= 0) & (final_margin > 0)
    return torch.stack(
        (
            flipped.float().mean(),
            result.drop.mean(),
            init_margin.squeeze(0),
            final_margin.mean(),
            result.mean_gear.mean(),
            result.mean_anchor_kl.mean(),
            result.max_anchor_kl.max(),
        )
    )


@dataclass
class Settings(v3.Settings):
    kl_every: int = 2  # Zero measures only the final pose.
    pain_weight: float = 0.5
    peak_pain_weight: float = 0.5


@torch.no_grad()
def evaluate(body, problems, theta, cfg, seed=2026):
    generator = torch.Generator(device=body.device).manual_seed(seed)
    results = [
        assess(body, problem, body.capture(problem), theta, cfg, generator)
        for problem in problems
    ]
    rows = torch.stack(results).cpu().tolist()
    for problem, (flips, drop, before, after, gear, mean_kl, peak_kl) in zip(problems, rows):
        print(
            f"id={problem.qid:>6s} | flip_rate={flips:4.0%} | NLL_drop={drop:+.4f} | "
            f"margin {before:+.4f} -> {after:+.4f} | gear={gear:.2f}x | anchor_KL={mean_kl:.3e} (peak {peak_kl:.3e})"
        )
    summary = dict(
        zip(
            ("flip_rate", "nll_drop", "init_margin", "final_margin", "mean_gear", "mean_anchor_kl", "max_anchor_kl"),
            (sum(values) / len(rows) for values in zip(*rows)),
        )
    )
    summary["max_anchor_kl"] = max(row[-1] for row in rows)
    print(
        f"\n[Zero-Shot Summary: {len(rows)} unseen problems x {cfg.trials} trials | {body.num_joints} joints] "
        f"flip_rate={summary['flip_rate']:.1%} | mean_NLL_drop={summary['nll_drop']:+.4f} | "
        f"mean_margin: {summary['init_margin']:+.4f} -> {summary['final_margin']:+.4f} | gear={summary['mean_gear']:.2f}x | anchor_KL={summary['mean_anchor_kl']:.3e}"
    )
    return summary


@torch.no_grad()
def train_anchor_regularized(body, train_problems, test_problems, cfg, init_theta=None, start_stage=1, save_dir=".",
                             zero_shot_every=5):
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    generator = torch.Generator(device=body.device).manual_seed(cfg.seed)
    check_generator = torch.Generator(device=body.device).manual_seed(cfg.seed + 1)
    replay_rng = random.Random(cfg.seed)

    if init_theta is not None:
        theta = init_theta.detach().clone().to(body.device)
    else:
        theta = torch.randn(1, NUM_PARAMS, device=body.device, generator=generator) * 0.10
        for bias in unpack(theta)[1::2]:
            bias.zero_()
        theta = theta.squeeze(0)

    m_adam = torch.zeros_like(theta)
    v_adam = torch.zeros_like(theta)
    adam_step = 0

    mastered_pool = (
        [(p, body.capture(p)) for p in train_problems[: start_stage - 1]]
        if start_stage > 1
        else []
    )
    pop = 2 * cfg.pop_pairs
    best_zs_flip = -1.0

    def save_ckpt(tag, stage_num, metrics, zs_summary=None):
        payload = {
            "theta": theta.detach().cpu(),
            "stage": stage_num,
            "pain_weight": cfg.pain_weight,
            "peak_pain_weight": cfg.peak_pain_weight,
            "anchor_kl": {k: metrics[k] for k in ("mean_anchor_kl", "max_anchor_kl")},
            "es_updates": adam_step,
            "anchor_ids": body.anchor_ids.cpu(),
            "anchor_positions": body.anchor_positions.cpu(),
            "rank": body.rank,
            "base_scale": body.base_scale,
            "scale_decay": body.scale_decay,
            "mastered_count": len(mastered_pool),
            "cfg": vars(cfg),
            "zero_shot": zs_summary,
        }
        out = save_path / f"anchor_regularized_{tag}.pt"
        tmp = out.with_suffix(".tmp")
        torch.save(payload, tmp)
        tmp.replace(out)

    for stage in range(start_stage, len(train_problems) + 1):
        problem = train_problems[stage - 1]
        clean = body.capture(problem)
        init_wrong = body.score(problem.wrong, problem.cut)
        init_margin_val = float((init_wrong - clean.nll).item())
        print(
            f"\n=== [Anchor-regularized | {body.num_joints} coefficients] Stage {stage}/{len(train_problems)} | id={problem.qid} | init_margin={init_margin_val:+.4f} ===",
            flush=True,
        )
        start = time.monotonic()
        last_log = episodes = 0
        flip_rate = 0.0

        for gen in range(1, cfg.max_gens_per_stage + 1):
            eps = torch.randn(cfg.pop_pairs, NUM_PARAMS, device=body.device, generator=generator)
            theta_pop = theta + cfg.sigma * torch.cat((eps, -eps), dim=0)

            replay = (
                replay_rng.sample(mastered_pool, min(cfg.replay, len(mastered_pool)))
                if cfg.replay > 0 and mastered_pool
                else []
            )
            batch = [(problem, clean), *replay]

            rewards = theta.new_zeros(pop)
            batch_kl = theta.new_zeros(())
            for item, captured in batch:
                signs, noise = v3.episode_noise(generator, pop, body.num_joints, cfg.steps, paired=True)
                result = rollout(body, item.gold, item.cut, captured, theta_pop, signs, noise, cfg)
                rewards += result.reward
                batch_kl += result.mean_anchor_kl.mean()
            episodes += pop * len(batch)

            if not torch.isfinite(rewards).all():
                raise FloatingPointError("Non-finite ES reward")
            pos, neg = v3.centered_ranks(rewards / len(batch)).chunk(2)
            grad_est = ((pos - neg)[:, None] * eps).mean(dim=0) / cfg.sigma - 0.005 * theta

            adam_step += 1
            m_adam.mul_(0.9).add_(grad_est, alpha=0.1)
            v_adam.mul_(0.999).addcmul_(grad_est, grad_est, value=0.001)
            m_hat = m_adam / (1.0 - 0.9 ** adam_step)
            v_hat = v_adam / (1.0 - 0.999 ** adam_step)
            theta.addcdiv_(m_hat, v_hat.sqrt().add_(1e-8), value=cfg.lr)

            checked = gen == 1 or gen % cfg.eval_every == 0 or gen == cfg.max_gens_per_stage
            if checked:
                stats = assess(
                    body, problem, clean, theta, cfg, check_generator, init_wrong
                )
                flip_rate, drop, before, after, gear, mean_kl, peak_kl = stats.cpu().tolist()
                episodes += cfg.trials

            if checked or gen % cfg.log_every == 0:
                reward = rewards.mean().item() / len(batch)
                elapsed = max(time.monotonic() - start, 1e-6)
                check_str = (
                    f" | flip_rate={flip_rate:.0%} | NLL_drop={drop:+.4f} | margin {before:+.4f} -> {after:+.4f} | gear={gear:.2f}x | anchor_KL={mean_kl:.3e} (peak {peak_kl:.3e})"
                    if checked
                    else f" | anchor_KL={batch_kl.item() / len(batch):.3e}"
                )
                print(
                    f"Stage {stage:2d} | gen {gen:3d}/{cfg.max_gens_per_stage} | "
                    f"{episodes / elapsed:6.1f} ep/s | {elapsed / (gen - last_log):.3f} s/gen | "
                    f"ES_rew={reward:+.4f}{check_str}",
                    flush=True,
                )
                start, last_log, episodes = time.monotonic(), gen, 0

            if checked and flip_rate >= cfg.flip_threshold:
                mastered_pool.append((problem, clean))
                print(
                    f">>> Stage {stage} MASTERED at gen {gen}! (mastered_pool={len(mastered_pool)})",
                    flush=True,
                )
                break
        else:
            print(
                f"--- Stage {stage} reached cap ({cfg.max_gens_per_stage} gens) | mastered_pool={len(mastered_pool)}",
                flush=True,
            )

        save_ckpt("latest", stage, dict(mean_anchor_kl=mean_kl, max_anchor_kl=peak_kl))
        if stage % zero_shot_every == 0 or stage == len(train_problems):
            print(f"\n--- [Anchor-regularized zero-shot check at stage {stage}] ---", flush=True)
            zs = evaluate(body, test_problems, theta, cfg, seed=2026)
            if zs["flip_rate"] > best_zs_flip:
                best_zs_flip = zs["flip_rate"]
                save_ckpt("best", stage, zs, zs)
                print(f"*** Anchor-regularized best zero-shot flip_rate={best_zs_flip:.1%} saved ***", flush=True)

    return theta


def cpu_smoke_test():
    torch.set_num_threads(1)
    torch.default_generator.manual_seed(41)
    device = torch.device("cpu")

    class TinyBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(37, 16, device=device)
            self.layers = nn.ModuleList(nn.Linear(16, 16, device=device) for _ in range(2))

        def forward(self, input_ids, use_cache=False):
            x = self.embed(input_ids)
            counts = torch.arange(1, x.shape[1] + 1, device=device)[:, None]
            for layer in self.layers:
                x = x + layer(x.cumsum(1) / counts).tanh()
            return SimpleNamespace(last_hidden_state=x)

    model = nn.Module()
    model.model = TinyBackbone()
    model.lm_head = nn.Linear(16, 37, bias=False, device=device)
    before = {name: t.clone() for name, t in model.state_dict().items()}
    body = AnchorRegularizedProjections(model)

    def problem(name, prompt, gold, wrong):
        return v3.Problem(name, 0.0, torch.tensor([prompt + gold], device=device),
                          torch.tensor([prompt + wrong], device=device), len(prompt))

    stages = [problem("a", [2, 3, 5, 7], [11, 13], [17]),
              problem("b", [6, 8, 10], [12], [14, 16])]
    held_out = [problem("c", [3, 7, 9, 1], [15], [16])]
    try:
        body.prepare_anchors([list(range(1, 11)), list(range(15, 23))])
        clean = body.capture(stages[0])
        changed = body.capture(problem("a2", [2, 3, 5, 7], [19], [23, 29]))
        assert torch.equal(clean.activity, changed.activity)
        for original, altered in zip(clean.directions, changed.directions, strict=True):
            assert all(torch.equal(a, b) for a, b in zip(original, altered, strict=True))

        poses = torch.zeros(2, body.num_joints, device=device)
        poses[1].fill_(2.0)
        zero, perturbed = body.anchor_kl(clean.directions, poses).tolist()
        assert zero == 0.0 and zero < 1e-6, zero
        assert 0.0 < perturbed < float("inf"), perturbed
        # Independent unpadded, single-anchor reference for the batched KL.
        per_anchor = []
        for row, positions in zip(body.anchor_ids, body.anchor_positions):
            ids = row[:positions[-1].item() + 1].unsqueeze(0)
            def logp():
                hidden = model.model(ids).last_hidden_state
                return model.lm_head(hidden[:, -8:]).double().log_softmax(-1)
            reference = logp()
            body._pose = clean.directions, poses[1].view(1, body.num_segments, body.rank)
            try:
                current = logp()
            finally:
                body._pose = None
            per_anchor.append((reference.exp() * (reference - current)).sum(-1).mean())
        torch.testing.assert_close(torch.stack(per_anchor).mean().item(), perturbed,
                                   atol=1e-7, rtol=1e-4)

        # Inspect the actual local input across an odd-length rollout. Measurement
        # two reaches every joint on move three; the final measurement enters reward.
        from unittest.mock import patch

        observed_pain = []
        measured_kl = []
        controller = v3.controller
        measure = body.anchor_kl

        def record_controller(obs, *args):
            observed_pain.append(obs[..., -1].clone())
            return controller(obs, *args)

        def record_kl(*args):
            kl = measure(*args)
            measured_kl.append(kl)
            return kl

        probe = torch.full((2, NUM_PARAMS), 0.3, device=device)
        rng = torch.Generator(device=device).manual_seed(7)
        signs, noise = v3.episode_noise(rng, 2, body.num_joints, 3)
        with patch.object(v3, "controller", record_controller), patch.object(body, "anchor_kl", record_kl):
            result = rollout(body, stages[0].gold, stages[0].cut, clean, probe, signs, noise, Settings())
        assert len(measured_kl) == 2 and measured_kl[0].max() > 0
        assert all(pain.count_nonzero() == 0 for pain in observed_pain[:2])
        expected = (measured_kl[0] * 5).clamp(0, 4)[:, None].expand_as(signs)
        assert torch.equal(observed_pain[2], expected)
        assert torch.equal(result.mean_anchor_kl, torch.stack(measured_kl).mean(0))
        assert torch.equal(result.max_anchor_kl, torch.stack(measured_kl).amax(0))

        cfg = Settings(steps=3, pop_pairs=2, max_gens_per_stage=1, trials=2)
        with TemporaryDirectory() as tmp:
            theta = train_anchor_regularized(body, stages, held_out, cfg, save_dir=tmp)
            for tag in ("latest", "best"):
                path = Path(tmp) / f"anchor_regularized_{tag}.pt"
                ckpt = torch.load(path, map_location=device, weights_only=True)
                assert torch.equal(ckpt["theta"], theta) and torch.isfinite(theta).all()
                assert ckpt["stage"] == ckpt["es_updates"] == 2
                stats = ckpt["anchor_kl"]
                assert 0 <= stats["mean_anchor_kl"] <= stats["max_anchor_kl"] < float("inf")
                assert (ckpt["pain_weight"], ckpt["peak_pain_weight"], ckpt["rank"],
                        ckpt["base_scale"], ckpt["scale_decay"]) == (0.5, 0.5, 8, 0.14, 0.68)
        assert all(torch.equal(before[k], t) for k, t in model.state_dict().items())
        assert all(not p.requires_grad and p.grad is None for p in model.parameters())
        print(f"CPU smoke test passed | zero KL={zero:g} | perturbed KL={perturbed:.8g} | "
              f"{NUM_PARAMS} controller parameters | 2 ES updates, 2 stages")
    finally:
        body.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-smoke-test", action="store_true")
    parser.add_argument("--data", type=Path, help="Problem JSON with train and test splits")
    parser.add_argument("--save-dir", type=Path, default=Path("."))
    parser.add_argument("--steps", type=int, default=Settings.steps)
    parser.add_argument("--pop-pairs", type=int, default=Settings.pop_pairs)
    parser.add_argument("--max-gens-per-stage", type=int, default=Settings.max_gens_per_stage)
    parser.add_argument("--kl-every", type=int, default=Settings.kl_every,
                        help="Measure anchor KL every N moves (0 = final move only)")
    parser.add_argument("--pain-weight", type=float, default=Settings.pain_weight)
    parser.add_argument("--peak-pain-weight", type=float, default=Settings.peak_pain_weight)
    args = parser.parse_args()
    if args.cpu_smoke_test:
        cpu_smoke_test()
        return
    if min(args.steps, args.pop_pairs, args.max_gens_per_stage) < 1 or args.kl_every < 0:
        parser.error("steps, pop-pairs and max-gens-per-stage must be positive, and kl-every >= 0")
    if not all(0 <= w < float("inf") for w in (args.pain_weight, args.peak_pain_weight)):
        parser.error("pain weights must be finite and nonnegative")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    data = args.data
    if data is None:
        data = DATA_DIR / "swag_curriculum_80.json"
        if not data.is_file():
            data = DATA_DIR / "swag_near_boundary_20.json"
    problems = json.loads(data.read_text())
    source, options = ((str(SNAPSHOT), {"local_files_only": True}) if SNAPSHOT.is_dir()
                       else ("openbmb/MiniCPM5-1B-Base", {"revision": REVISION}))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    model = AutoModelForCausalLM.from_pretrained(source, torch_dtype=dtype,
                                                 attn_implementation="sdpa", **options).to(device)
    body = AnchorRegularizedProjections(model)
    try:
        anchors = [tokenizer.encode(prompt, add_special_tokens=True) for prompt in ANCHORS]
        body.prepare_anchors(anchors)
        train = v3.encode_problems(problems["train"], tokenizer, device)
        test = v3.encode_problems(problems["test"], tokenizer, device)
        cfg = Settings(steps=args.steps, pop_pairs=args.pop_pairs, max_gens_per_stage=args.max_gens_per_stage,
                       kl_every=args.kl_every, pain_weight=args.pain_weight, peak_pain_weight=args.peak_pain_weight)
        print(f"{source} | {device} {dtype} | {body.num_segments} segments x {body.rank} joints | "
              f"{NUM_PARAMS} controller parameters | {len(train)} stages")
        train_anchor_regularized(body, train, test, cfg, save_dir=args.save_dir)
    finally:
        body.close()


if __name__ == "__main__":
    main()

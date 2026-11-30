"""
V3 Centipede Robot: Hierarchical Joints (Shoulder-to-Fingertip) +
Continuous Log-Scale Gear + Inter-Segment Wave Propagation on Frozen LLM.
"""

import random
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Problem:
    qid: str
    base_margin: float
    gold: torch.Tensor
    wrong: torch.Tensor
    cut: int


def encode_problems(rows, tokenizer, device):
    bos = [] if tokenizer.bos_token_id is None else [tokenizer.bos_token_id]
    encoded = []
    for row in rows:
        prompt_text = row.get("prompt", row.get("gold_prompt"))
        prompt = bos + tokenizer.encode(prompt_text, add_special_tokens=False)
        gold_resp = tokenizer.encode(row["gold_cont"], add_special_tokens=False)
        wrong_resp = tokenizer.encode(row["wrong_cont"], add_special_tokens=False)
        if not prompt or not gold_resp or not wrong_resp:
            raise ValueError(f"{row['id']} needs non-empty prompt and continuations")
        gold = torch.tensor([prompt + gold_resp], device=device, dtype=torch.long)
        wrong = torch.tensor([prompt + wrong_resp], device=device, dtype=torch.long)
        encoded.append(Problem(str(row["id"]), float(row["base_margin"]), gold, wrong, len(prompt)))
    return encoded


@dataclass
class Capture:
    directions: tuple
    activity: torch.Tensor
    nll: torch.Tensor


# ==========================================
# Layer 1: Hierarchical Centipede Body (Shoulder -> Fingertip)
# ==========================================
class CentipedeBody:
    """
    Exposes R orthogonal joints per internal linear projection with geometric scale hierarchy:
      r = 0   : 'Shoulder' macro-joint (bold movement, scale = base_scale)
      r = 1..R-1 : 'Elbow -> Fingertip' micro-joints (fine surgical movement, scale = base_scale * decay^r)
    """

    def __init__(self, model, rank=8, base_scale=0.14, scale_decay=0.68):
        self.model = model.eval().requires_grad_(False)
        self.device = model.lm_head.weight.device
        self.dtype = model.lm_head.weight.dtype
        self.rank = int(rank)
        self.base_scale = float(base_scale)
        self.scale_decay = float(scale_decay)

        joints = [
            (name, module)
            for name, module in model.model.named_modules()
            if isinstance(module, nn.Linear)
        ]
        if not joints:
            raise ValueError("No internal linear projections found")
        self.names = tuple(name for name, _ in joints)
        self.num_segments = len(self.names)
        self.num_joints = self.num_segments * self.rank

        # Geometric scale hierarchy per rank [R] and normalized tier label [+1 (shoulder) .. -1 (fingertip)]
        r_idx = torch.arange(self.rank, device=self.device, dtype=torch.float32)
        self.rank_scales = self.base_scale * (self.scale_decay ** r_idx)
        tier_1d = torch.linspace(1.0, -1.0, self.rank, device=self.device, dtype=torch.float32) if self.rank > 1 else torch.zeros(1, device=self.device)
        self.tier_labels = tier_1d.repeat(self.num_segments)  # [num_joints]

        self._capture_entries = None
        self._pose = None
        self._handles = [
            module.register_forward_hook(self._hook(index))
            for index, (_, module) in enumerate(joints)
        ]

    def close(self):
        for handle in self._handles:
            handle.remove()

    def _hook(self, index):
        def hook(module, args, output):
            if self._capture_entries is not None:
                # Observe ONLY prompt tail (up to last 16 tokens): zero answer leak.
                x_tail = args[0][0, -16:].float()  # [L, cols]
                cols = x_tail.shape[1]
                r = self.rank
                _, _, vh = torch.linalg.svd(x_tail, full_matrices=False)
                v = vh[:r].T  # [cols, min(L, r)]
                if v.shape[1] < r:
                    pad_gen = torch.Generator(device=x_tail.device).manual_seed(2000 + index)
                    extra = torch.randn(cols, r - v.shape[1], device=x_tail.device, generator=pad_gen)
                    v, _ = torch.linalg.qr(torch.cat((v, extra), dim=1), mode="reduced")

                natural = (module.weight @ v.to(module.weight.dtype)).float()  # [rows, r]
                norms = natural.norm(dim=0).clamp_min(1e-8)  # [r]
                u_t = (natural / norms[None, :]).T.contiguous().to(output.dtype)  # [r, rows]
                # Pre-fuse hierarchical shoulder-to-fingertip scale into v_scaled
                scales = self.rank_scales * norms
                v_scaled = (v * scales[None, :]).contiguous().to(args[0].dtype)  # [cols, r]
                load = (x_tail @ v).square().mean(dim=0).sqrt()  # [r]
                self._capture_entries[index] = (v_scaled, u_t, load)
                return None

            if self._pose is not None:
                directions, signed_w_3d = self._pose
                v_scaled, u_t = directions[index]
                proj = torch.matmul(args[0], v_scaled) * signed_w_3d[:, index, None, :]
                return output + torch.matmul(proj, u_t)
            return None

        return hook

    @torch.no_grad()
    def score(self, ids, cut, directions=None, signed_w=None):
        """Compute mean continuation NLL on [cut:] only."""
        if signed_w is None:
            self._pose = None
        else:
            pop = signed_w.shape[0]
            self._pose = (directions, signed_w.to(self.dtype).view(pop, self.num_segments, self.rank))
            ids = ids.expand(pop, -1)
        try:
            hidden = self.model.model(input_ids=ids, use_cache=False).last_hidden_state
            logits = self.model.lm_head(hidden[:, cut - 1 : -1, :])
            targets = ids[:, cut:]
            losses = F.cross_entropy(
                logits.float().flatten(0, 1), targets.reshape(-1), reduction="none"
            )
            return losses.reshape_as(targets).mean(dim=1)
        finally:
            self._pose = None

    @torch.no_grad()
    def capture(self, problem):
        """Capture hierarchical orthogonal axes strictly from prompt tokens."""
        entries = [None] * self.num_segments
        prompt_ids = problem.gold[:, : problem.cut]
        self._capture_entries = entries
        try:
            self.model.model(input_ids=prompt_ids, use_cache=False)
        finally:
            self._capture_entries = None
        if any(entry is None for entry in entries):
            raise RuntimeError("Prompt capture pass did not visit every segment")
        activity = torch.cat([entry[2] for entry in entries], dim=0)
        activity = (activity / activity.mean().clamp_min(1e-8)).clamp(0.0, 5.0)
        nll = self.score(problem.gold, problem.cut)
        return Capture(tuple(entry[:2] for entry in entries), activity, nll)


# ==========================================
# Layer 2: Centipede Wave-Coupled Variable-Gear Brain (811 params)
# ==========================================
OBS_DIM = 10
MEM_DIM = 8
HIDDEN_DIM = 16
FEATURE_DIM = OBS_DIM + MEM_DIM
SHAPES = (
    (FEATURE_DIM, MEM_DIM),
    (1, MEM_DIM),
    (FEATURE_DIM, HIDDEN_DIM),
    (1, HIDDEN_DIM),
    (FEATURE_DIM, HIDDEN_DIM),
    (1, HIDDEN_DIM),
    (HIDDEN_DIM, 3),  # [raw_dir, raw_gear, raw_std]
    (1, 3),
)
SIZES = tuple(rows * cols for rows, cols in SHAPES)
NUM_PARAMS = sum(SIZES)


def unpack(theta_pop):
    return tuple(
        block.reshape(-1, *shape) for block, shape in zip(theta_pop.split(SIZES, dim=1), SHAPES)
    )


def controller(obs, h, weights, noise):
    w_h, b_h, w_u, b_u, w_v, b_v, w_out, b_out = weights
    inp = torch.cat((obs, h), dim=-1)
    h = (torch.bmm(inp, w_h) + b_h).tanh()
    inp2 = torch.cat((obs, h), dim=-1)
    gated = (torch.bmm(inp2, w_u) + b_u).tanh() * (torch.bmm(inp2, w_v) + b_v).tanh()
    raw_dir, raw_gear, raw_std = (torch.bmm(gated, w_out) + b_out).unbind(dim=-1)
    # Continuous log-scale gear: ~0.26x (surgical tweezer) to ~3.86x (bold stride)
    gear = torch.exp(1.35 * raw_gear.tanh())
    dw = gear * (0.22 * raw_dir.tanh() + 0.10 * (raw_std - 1.5).sigmoid() * noise)
    return h, dw, gear


def episode_noise(generator, pop, joints, steps, paired=False):
    if paired and pop % 2:
        raise ValueError("Antithetic population size must be even")
    count = pop // 2 if paired else pop
    shape = (count, joints)
    signs = (2 * torch.randint(2, shape, generator=generator, device=generator.device) - 1).float()
    noise = torch.randn(steps, *shape, generator=generator, device=generator.device)
    if paired:
        signs = torch.cat((signs, signs), dim=0)
        noise = torch.cat((noise, noise), dim=1)
    return signs, noise


# ==========================================
# Layer 3: Wave-Coupled Rollout & Stage Curriculum
# ==========================================
@dataclass
class Rollout:
    reward: torch.Tensor
    drop: torch.Tensor
    final_nll: torch.Tensor
    signed_w: torch.Tensor
    mean_gear: torch.Tensor


@torch.no_grad()
def rollout(body, gold, cut, clean, theta_pop, signs, noise):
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
    cumulative_drop = torch.zeros_like(dist)
    cumulative_effort = torch.zeros_like(dist)
    gear_sum = torch.zeros_like(dist)

    for step_idx, step_noise in enumerate(noise.unbind(dim=0)):
        # Inter-segment centipede wave coupling along segment chain 0..M-1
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
            ),
            dim=-1,
        )  # [pop, joints, 10]

        h, dw, gear = controller(obs, h, weights, step_noise)
        new_w = (w + dw).clamp(-3.0, 3.0)
        prev_dw = new_w - w
        w = new_w
        signed_w = signs * w

        new_nll = body.score(gold, cut, clean.directions, signed_w)
        delta = dist - new_nll
        dist = new_nll
        cumulative_drop += clean.nll - dist
        cumulative_effort += prev_dw.square().mean(dim=1)
        gear_sum += gear.mean(dim=1)

    drop = clean.nll - dist
    reward = drop + (0.3 * cumulative_drop - 0.015 * cumulative_effort) / steps_total
    return Rollout(reward, drop, dist, signed_w, gear_sum / steps_total)


def centered_ranks(rewards):
    if rewards.numel() < 2:
        return torch.zeros_like(rewards)
    ordered, indices = rewards.sort()
    positions = torch.arange(rewards.numel(), device=rewards.device)
    starts = torch.cat((torch.ones_like(ordered[:1], dtype=torch.bool), ordered[1:] != ordered[:-1]))
    ends = torch.cat((starts[1:], starts[:1]))
    low = torch.where(starts, positions, 0).cummax(dim=0).values
    high = torch.where(ends, positions, rewards.numel() - 1).flip(0).cummin(dim=0).values.flip(0)
    utilities = (low + high) / (2 * (rewards.numel() - 1)) - 0.5
    return torch.empty_like(rewards).scatter_(0, indices, utilities)


@torch.no_grad()
def assess(body, problem, clean, theta, steps, trials, generator, init_wrong=None):
    signs, noise = episode_noise(generator, trials, body.num_joints, steps)
    result = rollout(
        body, problem.gold, problem.cut, clean, theta.expand(trials, -1), signs, noise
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
        )
    )


@dataclass
class Settings:
    steps: int = 12
    pop_pairs: int = 16
    max_gens_per_stage: int = 350
    replay: int = 1
    eval_every: int = 25
    log_every: int = 10
    trials: int = 8
    flip_threshold: float = 0.75
    sigma: float = 0.05
    lr: float = 0.025
    seed: int = 42


@torch.no_grad()
def evaluate(body, problems, theta, steps, trials=8, seed=2026):
    generator = torch.Generator(device=body.device).manual_seed(seed)
    results = [
        assess(body, problem, body.capture(problem), theta, steps, trials, generator)
        for problem in problems
    ]
    rows = torch.stack(results).cpu().tolist()
    for problem, (flips, drop, before, after, gear) in zip(problems, rows):
        print(
            f"id={problem.qid:>6s} | flip={flips:4.0%} | NLL_drop={drop:+.4f} | "
            f"margin {before:+.4f} -> {after:+.4f} | gear={gear:.2f}x"
        )
    summary = dict(
        zip(
            ("flip_rate", "nll_drop", "init_margin", "final_margin", "mean_gear"),
            (sum(values) / len(rows) for values in zip(*rows)),
        )
    )
    print(
        f"\n[Zero-Shot Summary: {len(rows)} unseen problems x {trials} trials | {body.num_joints} joints] "
        f"flip_rate={summary['flip_rate']:.1%} | mean_NLL_drop={summary['nll_drop']:+.4f} | "
        f"mean_margin: {summary['init_margin']:+.4f} -> {summary['final_margin']:+.4f} | gear={summary['mean_gear']:.2f}x"
    )
    return summary


@torch.no_grad()
def train_centipede(body, train_problems, test_problems, cfg, init_theta=None, start_stage=1, save_dir=".", zero_shot_every=5):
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

    def save_ckpt(tag, stage_num, zs_summary=None):
        payload = {
            "theta": theta.detach().cpu(),
            "stage": stage_num,
            "rank": body.rank,
            "base_scale": body.base_scale,
            "scale_decay": body.scale_decay,
            "mastered_count": len(mastered_pool),
            "cfg": vars(cfg),
            "zero_shot": zs_summary,
        }
        out = save_path / f"centipede_v3_rank{body.rank}_{tag}.pt"
        torch.save(payload, out)
        drive_dir = Path("/content/drive/MyDrive/Colab Notebooks")
        if drive_dir.exists():
            torch.save(payload, drive_dir / out.name)

    try:
        for stage in range(start_stage, len(train_problems) + 1):
            problem = train_problems[stage - 1]
            clean = body.capture(problem)
            init_wrong = body.score(problem.wrong, problem.cut)
            init_margin_val = float((init_wrong - clean.nll).item())
            print(
                f"\n=== [Centipede V3 | {body.num_joints} joints] Stage {stage}/{len(train_problems)} | id={problem.qid} | init_margin={init_margin_val:+.4f} ===",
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
                for item, captured in batch:
                    signs, noise = episode_noise(generator, pop, body.num_joints, cfg.steps, paired=True)
                    result = rollout(body, item.gold, item.cut, captured, theta_pop, signs, noise)
                    rewards += result.reward
                episodes += pop * len(batch)

                pos, neg = centered_ranks(rewards / len(batch)).chunk(2)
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
                        body, problem, clean, theta, cfg.steps, cfg.trials, check_generator, init_wrong
                    )
                    flip_rate, drop, before, after, gear = stats.cpu().tolist()
                    episodes += cfg.trials

                if checked or gen % cfg.log_every == 0:
                    reward = rewards.mean().item() / len(batch)
                    elapsed = max(time.monotonic() - start, 1e-6)
                    check_str = (
                        f" | flip={flip_rate:.0%} | NLL_drop={drop:+.4f} | margin {before:+.4f} -> {after:+.4f} | gear={gear:.2f}x"
                        if checked
                        else ""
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

            save_ckpt("latest", stage)
            if stage % zero_shot_every == 0 or stage == len(train_problems):
                print(f"\n--- [Centipede V3 Zero-Shot Check @ Stage {stage}] ---", flush=True)
                zs = evaluate(body, test_problems, theta, steps=cfg.steps, trials=cfg.trials, seed=2026)
                if zs["flip_rate"] > best_zs_flip:
                    best_zs_flip = zs["flip_rate"]
                    save_ckpt("best", stage, zs)
                    print(f"*** New BEST Centipede V3 zero-shot flip_rate={best_zs_flip:.1%} saved! ***", flush=True)

    except KeyboardInterrupt:
        print("\n[Interrupted by user] Saving latest Centipede V3 theta...", flush=True)
        save_ckpt("latest", stage)

    return theta

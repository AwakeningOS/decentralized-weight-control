"""Pure physical-robot weight-knob learning on frozen MiniCPM5-1B-Base."""

import random
import time
from dataclasses import dataclass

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


class Body:
    """Frozen LLM body exposing all 168 internal linear projections as free rank-1 joints."""

    def __init__(self, model, joint_scale=0.12):
        self.model = model.eval().requires_grad_(False)
        self.device = model.lm_head.weight.device
        self.dtype = model.lm_head.weight.dtype
        self.joint_scale = joint_scale
        joints = [
            (name, module)
            for name, module in model.model.named_modules()
            if isinstance(module, nn.Linear)
        ]
        if not joints:
            raise ValueError("No internal linear projections found")
        self.names = tuple(name for name, _ in joints)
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
                # Observe ONLY the prompt tail (up to last 8 tokens before continuation): zero answer leak.
                x_tail = args[0][0, -8:].float()
                v = F.normalize(x_tail.mean(dim=0), dim=0)
                natural = (module.weight @ v.to(module.weight.dtype)).float()
                scale = self.joint_scale * natural.norm()
                u = F.normalize(natural, dim=0).to(output.dtype)
                v_scaled = (scale * v).to(args[0].dtype)
                load = (x_tail @ v).square().mean().sqrt()
                self._capture_entries[index] = (v_scaled, u, load)
                return None

            if self._pose is not None:
                directions, signed_w = self._pose
                v_scaled, u = directions[index]
                proj = torch.matmul(args[0], v_scaled) * signed_w[:, index, None]
                return torch.addcmul(output, proj.unsqueeze(-1), u)
            return None

        return hook

    @torch.no_grad()
    def score(self, ids, cut, directions=None, signed_w=None):
        """Compute mean continuation NLL on [cut:] only (skips prompt logits for speed)."""
        self._pose = None if signed_w is None else (directions, signed_w.to(self.dtype))
        if signed_w is not None:
            ids = ids.expand(signed_w.shape[0], -1)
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
        """Set joint axes and local load strictly from the problem prompt, then measure baseline NLL."""
        entries = [None] * len(self.names)
        prompt_ids = problem.gold[:, : problem.cut]
        self._capture_entries = entries
        try:
            self.model.model(input_ids=prompt_ids, use_cache=False)
        finally:
            self._capture_entries = None
        if any(entry is None for entry in entries):
            raise RuntimeError("Prompt capture pass did not visit every joint")
        activity = torch.stack([entry[2] for entry in entries])
        activity = (activity / activity.mean().clamp_min(1e-8)).clamp(0.0, 5.0)
        nll = self.score(problem.gold, problem.cut)
        return Capture(tuple(entry[:2] for entry in entries), activity, nll)


# ==========================================
# Layer 2: Shared Recurrent Gated Controller (386 params)
# ==========================================
MEM_DIM = 6
HIDDEN_DIM = 12
FEATURE_DIM = 5 + MEM_DIM
SHAPES = (
    (FEATURE_DIM, MEM_DIM),
    (1, MEM_DIM),
    (FEATURE_DIM, HIDDEN_DIM),
    (1, HIDDEN_DIM),
    (FEATURE_DIM, HIDDEN_DIM),
    (1, HIDDEN_DIM),
    (HIDDEN_DIM, 2),
    (1, 2),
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
    # Multiplicative gate captures 3-factor sign switching (prev_dw * activity * delta)
    gated = (torch.bmm(inp2, w_u) + b_u).tanh() * (torch.bmm(inp2, w_v) + b_v).tanh()
    mu, raw_std = (torch.bmm(gated, w_out) + b_out).unbind(dim=-1)
    dw = 0.25 * mu.tanh() + 0.12 * (raw_std - 1.5).sigmoid() * noise
    return h, dw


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
# Layer 3: Batched Episode Rollout & Curriculum ES
# ==========================================
@dataclass
class Rollout:
    reward: torch.Tensor
    drop: torch.Tensor
    final_nll: torch.Tensor
    signed_w: torch.Tensor


@torch.no_grad()
def rollout(body, gold, cut, clean, theta_pop, signs, noise):
    """Run K control steps for all P candidates in parallel with gold-only NLL broadcast."""
    if noise.shape[0] == 0:
        raise ValueError("Episode needs at least one step")
    pop, joints = signs.shape
    weights = unpack(theta_pop)
    w = clean.activity.new_zeros(pop, joints)
    prev_dw = torch.zeros_like(w)
    h = w.new_zeros(pop, joints, MEM_DIM)
    activity = clean.activity.expand_as(w)
    dist = clean.nll.expand(pop)
    delta = torch.zeros_like(dist)
    cumulative_drop = torch.zeros_like(dist)
    cumulative_effort = torch.zeros_like(dist)

    for step_noise in noise.unbind(dim=0):
        obs = torch.stack(
            (
                w,
                prev_dw,
                activity,
                (delta * 10.0).clamp(-2.0, 2.0)[:, None].expand_as(w),
                dist.clamp(0.0, 6.0)[:, None].expand_as(w),
            ),
            dim=-1,
        )
        h, dw = controller(obs, h, weights, step_noise)
        new_w = (w + dw).clamp(-1.5, 1.5)
        prev_dw = new_w - w
        w = new_w
        signed_w = signs * w
        new_nll = body.score(gold, cut, clean.directions, signed_w)
        delta = dist - new_nll
        dist = new_nll
        cumulative_drop += clean.nll - dist
        cumulative_effort += prev_dw.square().mean(dim=1)

    drop = clean.nll - dist
    reward = drop + (0.3 * cumulative_drop - 0.02 * cumulative_effort) / noise.shape[0]
    return Rollout(reward, drop, dist, signed_w)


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
    """Test whether theta flips wrong -> right across fresh random joint polarities."""
    signs, noise = episode_noise(generator, trials, len(body.names), steps)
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
        (flipped.float().mean(), result.drop.mean(), init_margin.squeeze(0), final_margin.mean())
    )


@dataclass
class Settings:
    steps: int = 10
    pop_pairs: int = 16  # 32 parallel candidates per generation (saturates A100/H100)
    max_gens_per_stage: int = 2_000  # Up to 64,000 episodes per problem before moving on
    replay: int = 1  # Mix 1 mastered problem per generation to prevent overwriting
    eval_every: int = 25
    log_every: int = 10
    trials: int = 8
    flip_threshold: float = 0.75
    sigma: float = 0.06
    lr: float = 0.03
    seed: int = 42


@torch.no_grad()
def train(body, problems, cfg):
    generator = torch.Generator(device=body.device).manual_seed(cfg.seed)
    check_generator = torch.Generator(device=body.device).manual_seed(cfg.seed + 1)
    replay_rng = random.Random(cfg.seed)

    theta = torch.randn(1, NUM_PARAMS, device=body.device, generator=generator) * 0.12
    for bias in unpack(theta)[1::2]:
        bias.zero_()
    theta = theta.squeeze(0)

    # Pure tensor Adam state (no autograd overhead)
    m_adam = torch.zeros_like(theta)
    v_adam = torch.zeros_like(theta)
    adam_step = 0

    mastered_pool = []
    pop = 2 * cfg.pop_pairs

    for stage, problem in enumerate(problems, 1):
        clean = body.capture(problem)
        init_wrong = body.score(problem.wrong, problem.cut)
        init_margin_val = float((init_wrong - clean.nll).item())
        print(
            f"\n=== Stage {stage}/{len(problems)} | id={problem.qid} | init_margin={init_margin_val:+.4f} ===",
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
                signs, noise = episode_noise(
                    generator, pop, len(body.names), cfg.steps, paired=True
                )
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
                flip_rate, drop, before, after = stats.cpu().tolist()
                episodes += cfg.trials

            if checked or gen % cfg.log_every == 0:
                reward = rewards.mean().item() / len(batch)
                elapsed = max(time.monotonic() - start, 1e-6)
                check_str = (
                    f" | flip={flip_rate:.0%} | NLL_drop={drop:+.4f} | margin {before:+.4f} -> {after:+.4f}"
                    if checked
                    else ""
                )
                print(
                    f"Stage {stage:2d} | gen {gen:4d}/{cfg.max_gens_per_stage} | "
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

    return theta


@torch.no_grad()
def evaluate(body, problems, theta, steps, trials=8, seed=2026):
    generator = torch.Generator(device=body.device).manual_seed(seed)
    results = [
        assess(body, problem, body.capture(problem), theta, steps, trials, generator)
        for problem in problems
    ]
    rows = torch.stack(results).cpu().tolist()
    for problem, (flips, drop, before, after) in zip(problems, rows):
        print(
            f"id={problem.qid:>6s} | flip={flips:4.0%} | NLL_drop={drop:+.4f} | "
            f"margin {before:+.4f} -> {after:+.4f}"
        )
    summary = dict(
        zip(
            ("flip_rate", "nll_drop", "init_margin", "final_margin"),
            (sum(values) / len(rows) for values in zip(*rows)),
        )
    )
    print(
        f"\n[Zero-Shot Summary: {len(rows)} unseen problems x {trials} random-polarity trials] "
        f"flip_rate={summary['flip_rate']:.1%} | mean_NLL_drop={summary['nll_drop']:+.4f} | "
        f"mean_margin: {summary['init_margin']:+.4f} -> {summary['final_margin']:+.4f}"
    )
    return summary

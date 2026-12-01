"""Prompt-conditioned, derivative-free low-rank control of a frozen decoder."""

import argparse
from contextlib import contextmanager, ExitStack
from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Protocol

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .dwc_v2_data import HOLDOUT_PER_BANK, MAX_LENGTH, TRAIN_PER_BANK, TUNE_PER_BANK
else:
    from dwc_v2_data import HOLDOUT_PER_BANK, MAX_LENGTH, TRAIN_PER_BANK, TUNE_PER_BANK


RANK = 3
HELMERT = (
    (1. / math.sqrt(3.),) * RANK,
    (1. / math.sqrt(2.), -1. / math.sqrt(2.), 0.),
    (1. / math.sqrt(6.), 1. / math.sqrt(6.), -2. / math.sqrt(6.)),
)
ROLES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
FEATURES = 16
LIMIT = 2.5
ACTIVE_FRACTION = .25
POSE_BATCH = 12
DEFAULT_KL_PENALTY = .5
ABLATIONS = (
    "none",
    "gain-only",
    "no-predictive-sensors",
    "no-sparse-gating",
    "no-credit-trace",
    "dense-no-credit",
    "gold-nll",
)
ANCHORS = (
    "When water freezes in a shallow pond, the surface begins to",
    "After reading the letter twice, the young musician decided to",
)


@dataclass(frozen=True)
class LinearBasis:
    module: nn.Linear
    u: torch.Tensor  # [out_features, rank]
    v: torch.Tensor  # [in_features, rank]
    scale: torch.Tensor  # [rank]


@dataclass(frozen=True)
class LocalBasis:
    axes: tuple[LinearBasis, ...]
    features: torch.Tensor  # [modules, rank, features]


class BasisProvider(Protocol):
    def capture(self, prompt_ids: torch.Tensor, *, choice_tokens: tuple[int, ...] = ()) -> LocalBasis:
        """Build a basis from one unpadded prompt and optional visible choice labels."""
        ...


def unit(x):
    return F.normalize(x, dim=0, eps=1e-8)


def orthogonal_axes(candidates):
    """Complete a thin basis deterministically, including on rank-deficient prompts."""
    # Rescale before normalization so small nonzero candidates retain their directions.
    amplitude = candidates.abs().amax(dim=0)
    candidates = candidates / torch.where(amplitude > 0., amplitude, 1.)
    axes = []
    for candidate in candidates.unbind(1):
        candidate = unit(candidate)
        if axes:
            previous = torch.stack(axes, dim=1)
            fallback = torch.zeros_like(candidate).scatter_(0, previous.square().sum(1).argmin().view(1), 1.)
            candidate = candidate - previous @ (previous.T @ candidate)
            candidate = candidate - previous @ (previous.T @ candidate)
            fallback = fallback - previous @ (previous.T @ fallback)
            candidate = torch.where(candidate.norm() > 1e-5, candidate, fallback)
        else:
            fallback = torch.zeros_like(candidate)
            fallback[0] = 1.
            candidate = torch.where(candidate.norm() > 1e-5, candidate, fallback)
        axes.append(unit(candidate))
    return torch.stack(axes, dim=1)


def prompt_axes(x):
    """Balance the decision-token projection across all three input axes."""
    x = x[-16:].float()
    decision = x[-1]
    zero = torch.zeros_like(decision)
    prior_mean = x[:-1].mean(0) if len(x) >= 2 else zero
    velocity = decision - x[-2] if len(x) >= 3 else zero
    frame = orthogonal_axes(torch.stack((decision, prior_mean, velocity), dim=1))
    return frame @ x.new_tensor(HELMERT)


def norm_pullback(norm, x, directions):
    """Analytic transpose-Jacobian product in fp32 for RMSNorm or LayerNorm."""
    centered = isinstance(norm, nn.LayerNorm)
    eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", None))
    if eps is None and isinstance(norm, nn.RMSNorm):
        eps = torch.finfo(x.dtype).eps
    if eps is None:
        raise ValueError("Expected RMSNorm or LayerNorm with a defined epsilon")
    if centered:
        x = x - x.mean()
    gain = getattr(norm, "weight", None)
    g = directions if gain is None else directions * gain.float()[:, None]
    if centered:
        g = g - g.mean(0)
    inv_rms = (x.square().mean() + eps).rsqrt()
    z = x * inv_rms
    return (g - z[:, None] * (z @ g / x.numel())) * inv_rms


def rotate_half(x, dim=-1):
    first, second = x.chunk(2, dim=dim)
    return torch.cat((-second, first), dim=dim)


def linear_product(weight, directions):
    # Only cast the thin operand, including when weights use bfloat16.
    return (weight @ directions.to(weight.dtype)).float()


def attention_pullbacks(attention, q, k, v, position, target):
    """Pull back the final attention position through O, causal attention and RoPE."""
    width = attention.head_dim
    kv_heads = k.shape[-1] // width
    query_heads = q.numel() // width
    groups = attention.num_key_value_groups
    if query_heads != kv_heads * groups or width % 2 or k.shape != v.shape:
        raise ValueError("Incompatible query/key/value projection shapes")
    window = getattr(attention, "sliding_window", None)
    cos, sin = (component[0].float() for component in position)
    if window:
        k, v, cos, sin = (x[-window:] for x in (k, v, cos, sin))
    k = k.reshape(-1, kv_heads, width)
    v = v.reshape_as(k)
    q = q.reshape(kv_heads, groups, width)
    q_rot = q * cos[-1] + rotate_half(q) * sin[-1]
    k_rot = k * cos[:, None, :] + rotate_half(k) * sin[:, None, :]
    upstream = linear_product(attention.o_proj.weight.T, target).reshape(kv_heads, groups, width, -1)
    p = (torch.einsum("hgd,thd->hgt", q_rot, k_rot) * attention.scaling).softmax(-1)
    value_score = torch.einsum("thd,hgdc->hgtc", v, upstream)
    score_grad = p[..., None] * (value_score - (p[..., None] * value_score).sum(2, keepdim=True))
    q_grad = torch.einsum("hgtc,thd->hgdc", score_grad, k_rot) * attention.scaling
    k_grad = torch.einsum("hgc,hgd->hdc", score_grad[:, :, -1], q_rot) * attention.scaling
    v_grad = torch.einsum("hg,hgdc->hdc", p[:, :, -1], upstream)
    cos_t, sin_t = cos[-1, :, None], sin[-1, :, None]

    def undo_rope(g):
        return g * cos_t - rotate_half(g * sin_t, dim=-2)

    return tuple(g.reshape(-1, target.shape[1]) for g in (undo_rope(q_grad), undo_rope(k_grad), v_grad))


class PredictiveContrastBasis:
    """One clean prompt pass supplies the decision-token readout and all probes."""

    @torch.no_grad()
    def __init__(self, model, ablation="none"):
        if ablation not in ABLATIONS:
            raise ValueError(f"Unknown ablation {ablation}")
        self.model = model.eval().requires_grad_(False)
        self.ablation = ablation
        self.layers = tuple(model.model.layers)
        if not self.layers or model.config.hidden_act != "silu":
            raise ValueError("Expected decoder layers with SwiGLU projections")
        self.modules = tuple(
            tuple(getattr(layer.self_attn if role in ROLES[:4] else layer.mlp, role) for role in ROLES)
            for layer in self.layers
        )
        if any(not isinstance(m, nn.Linear) or min(m.in_features, m.out_features) < RANK
               for row in self.modules for m in row):
            raise ValueError("Expected seven rank-3-capable linear projections per layer")
        self.weight_scale = tuple(tuple(
            torch.linalg.vector_norm(m.weight, dtype=torch.float32) / math.sqrt(m.in_features)
            for m in row
        ) for row in self.modules)

    @torch.no_grad()
    def capture(self, prompt_ids: torch.Tensor, *, choice_tokens: tuple[int, ...] = ()) -> LocalBasis:
        if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1 or not prompt_ids.shape[1]:
            raise ValueError("Expected one nonempty unpadded prompt with shape (1, T)")
        observed, residuals, final = {}, {}, {}
        backbone = self.model.model

        def probe(index, role):
            def observe(_, args, output):
                y = output[0] if role in ("k_proj", "v_proj") else output[0, -1:]
                observed[index, role] = (args[0][0, -16:].float().clone(), y.float().clone())
            return observe

        def residual(index):
            def observe(_, args, kwargs):
                x = args[0] if args else kwargs["hidden_states"]
                residuals[index] = x[0, -1].float().clone()
            return observe

        def norm_input(_, args):
            final["x"] = args[0][0, -1].float().clone()

        def rotary_output(_, args, output):
            final["position"] = output

        with ExitStack() as hooks:
            hooks.callback(backbone.norm.register_forward_pre_hook(norm_input).remove)
            hooks.callback(backbone.rotary_emb.register_forward_hook(rotary_output).remove)
            for i, (layer, modules) in enumerate(zip(self.layers, self.modules)):
                hooks.callback(layer.register_forward_pre_hook(residual(i), with_kwargs=True).remove)
                for role, module in zip(ROLES, modules):
                    hooks.callback(module.register_forward_hook(probe(i, role)).remove)
            hidden = backbone(input_ids=prompt_ids, use_cache=False).last_hidden_state
        logits = self.model.lm_head(hidden[0, -1]).float()
        if choice_tokens:
            choices = torch.tensor(choice_tokens, device=logits.device)
            values, order = logits[choices].sort(descending=True, stable=True)
            indices = choices[order]
        else:
            values, indices = logits.topk(min(8, logits.numel()))
        readout = self.model.lm_head.weight[indices].float()
        contrasts = torch.stack((readout[0] - readout[1],
                                 readout[0] - values[1:].softmax(0) @ readout[1:]), dim=1)
        directions = unit(norm_pullback(backbone.norm, final["x"], contrasts))
        logp = logits.log_softmax(0)
        entropy = (-(logp.exp() * logp).sum() / math.log(logits.numel())).clamp(0, 1)
        gap = ((values[0] - values[1]) / 4.).tanh()
        axes, features = [], []
        for i, (layer, modules, scales) in enumerate(zip(self.layers, self.modules, self.weight_scale)):
            target = torch.cat((directions, unit(residuals[i])[:, None]), dim=1)
            q = observed[i, "q_proj"][1][-1]
            k = observed[i, "k_proj"][1]
            v = observed[i, "v_proj"][1]
            q_grad, k_grad, v_grad = attention_pullbacks(layer.self_attn, q, k, v, final["position"], target)
            down = linear_product(layer.mlp.down_proj.weight.T, target)
            gate = observed[i, "gate_proj"][1][-1]
            up = observed[i, "up_proj"][1][-1]
            sigmoid = gate.sigmoid()
            gate_grad = (up * sigmoid * (1. + gate * (1. - sigmoid)))[:, None] * down
            up_grad = F.silu(gate)[:, None] * down
            pullbacks = (q_grad, k_grad, v_grad, target, gate_grad, up_grad, target)
            depth = 2. * i / max(1, len(self.layers) - 1) - 1.
            for role_id, (role, m, scale, pullback) in enumerate(zip(ROLES, modules, scales, pullbacks)):
                x, y = observed[i, role]
                v_axis = prompt_axes(x)
                # Summing the rotated columns recovers e_0 up to the Helmert factor.
                decision_axis = v_axis.sum(dim=1, keepdim=True) / math.sqrt(RANK)
                mapped = linear_product(m.weight, torch.cat((decision_axis, v_axis), dim=1))
                gain, mapped_axes = mapped[:, :1], mapped[:, 1:]
                magnitude = mapped_axes.norm(dim=0)
                u = (unit(mapped_axes) if self.ablation == "gain-only" else
                     orthogonal_axes(torch.cat((gain, pullback[:, :2]), dim=1)))
                reference = gain.norm().maximum((.1 * scale).clamp_min(1e-5))
                # With unit coefficients, the combined decision-token update is 14% of this gain reference.
                size = (.14 * reference).expand(RANK)
                axes.append(LinearBasis(m, u, v_axis, size))
                tail = unit(y[-1])
                role_features = x.new_zeros(RANK, len(ROLES))
                role_features[:, role_id] = 1.
                input_rms = (x @ v_axis).square().mean(0).sqrt() / x.square().mean().sqrt().clamp_min(1e-6)
                static = torch.stack((
                    x.new_full((RANK,), depth), x.new_tensor((-1., 0., 1.)),
                    input_rms.log1p().tanh(), (magnitude / scale.clamp_min(1e-6)).log1p().tanh(),
                    (tail @ u).clamp(-1, 1), (tail @ unit(pullback[:, 0])).expand(RANK).clamp(-1, 1),
                    (tail @ unit(pullback[:, 2])).expand(RANK).clamp(-1, 1),
                    entropy.expand(RANK), gap.expand(RANK),
                ), dim=1)
                if self.ablation == "no-predictive-sensors":
                    static[:, [4, 5, 7, 8]] = 0.
                features.append(torch.cat((role_features, static), dim=1))
        return LocalBasis(tuple(axes), torch.stack(features))


@contextmanager
def edit_basis(basis):
    """Temporarily bind functional linear updates for this basis."""
    @dataclass
    class AppliedPose:
        coefficients: torch.Tensor | None = None

    applied = AppliedPose()

    def make_hook(index, axis):
        v = (axis.v * axis.scale).to(axis.module.weight.dtype).contiguous()
        u_t = axis.u.T.to(axis.module.weight.dtype).contiguous()

        def hook(_, args, output):
            if applied.coefficients is not None:
                x = args[0]
                c = applied.coefficients[:, index, None, :]
                return output + (((x @ v) * c) @ u_t)
        return hook

    with ExitStack() as hooks:
        for i, axis in enumerate(basis.axes):
            hooks.callback(axis.module.register_forward_hook(make_hook(i, axis)).remove)
        yield applied


@dataclass(frozen=True)
class Score:
    nll: torch.Tensor  # [poses, choices]
    kl: torch.Tensor  # [poses]

    def margin(self, gold):
        others = torch.cat((self.nll[:, :gold], self.nll[:, gold + 1:]), dim=1)
        return others.amin(1) - self.nll[:, gold]

    def correct(self, gold):
        return self.nll.argmin(1) == gold


class DecisionBatch:
    """Score all choices and independent anchor positions in one decoder call per chunk."""

    def __init__(self, model, example, anchors, pad_id, pose_batch=POSE_BATCH):
        if pose_batch < 1 or not anchors or any(not a for a in anchors):
            raise ValueError("Expected a positive pose batch and nonempty anchors")
        self.model, self.gold, self.pose_batch = model, example.gold, pose_batch
        self.device = model.lm_head.weight.device
        rows = (*example.sequences, *anchors)
        self.rows = len(rows)
        max_length = max(map(len, rows))
        self.ids = torch.tensor([list(row) + [pad_id] * (max_length - len(row)) for row in rows],
                                dtype=torch.long, device=self.device)
        row_idx, pos, tokens, ends = [], [], [], [0]
        for i, row in enumerate(example.sequences):
            row_idx.extend([i] * (len(row) - example.cut))
            pos.extend(range(example.cut - 1, len(row) - 1))
            tokens.extend(row[example.cut:])
            ends.append(len(tokens))
        self.ranges = tuple(zip(ends, ends[1:]))
        self.rows_idx, self.pos, self.tokens = (torch.tensor(v, device=self.device) for v in (row_idx, pos, tokens))
        self.anchor_rows = torch.arange(len(example.sequences), self.rows, device=self.device)
        self.anchor_pos = torch.tensor([len(a) - 1 for a in anchors], device=self.device)
        self.forwards = 0
        self.forward_rows = 0

    def _forward(self, editor=None, poses=None):
        count = 1 if poses is None else len(poses)
        ids = self.ids.repeat(count, 1)
        if poses is not None:
            if editor is None:
                raise ValueError("An editor is required for nonempty poses")
            editor.coefficients = poses.to(self.model.lm_head.weight.dtype).repeat_interleave(self.rows, dim=0)
        try:
            self.forwards += 1
            self.forward_rows += len(ids)
            hidden = self.model.model(input_ids=ids, use_cache=False).last_hidden_state
        finally:
            if editor is not None:
                editor.coefficients = None
        hidden = hidden.reshape(count, *self.ids.shape, -1)
        tail = hidden[:, self.rows_idx, self.pos].flatten(0, 1)
        targets = self.tokens.repeat(count)
        losses = torch.cat([
            F.cross_entropy(self.model.lm_head(x).float(), t, reduction="none")
            for x, t in zip(tail.split(128), targets.split(128))
        ]).reshape(count, -1)
        nll = torch.stack([losses[:, a:b].mean(1) for a, b in self.ranges], dim=1)
        anchor = self.model.lm_head(hidden[:, self.anchor_rows, self.anchor_pos]).float().log_softmax(-1)
        return nll, anchor

    @torch.no_grad()
    def clean(self):
        nll, logp = self._forward()
        return Score(nll, nll.new_zeros(1)), logp

    @torch.no_grad()
    def measure(self, editor, poses, anchor_logp):
        nlls, kls = [], []
        for chunk in poses.split(self.pose_batch):
            nll, logp = self._forward(editor, chunk)
            kl = (anchor_logp.exp() * (anchor_logp - logp)).sum(-1).mean(-1).clamp_min(0.)
            nlls.append(nll)
            kls.append(kl)
        return Score(torch.cat(nlls), torch.cat(kls))


def objective(score, baseline, gold, ablation="none"):
    if ablation == "gold-nll":
        return baseline.nll[:, gold] - score.nll[:, gold] - DEFAULT_KL_PENALTY * score.kl
    old, new = baseline.margin(gold), score.margin(gold)
    smooth_gain = (new / .2).sigmoid() - (old / .2).sigmoid()
    hard_gain = score.correct(gold).float() - baseline.correct(gold).float()
    return new - old + .25 * smooth_gain + .25 * hard_gain - DEFAULT_KL_PENALTY * score.kl


def verifier_score(score, baseline, gold, kl_penalty):
    return score.margin(gold) - baseline.margin(gold) - kl_penalty * score.kl


class DecisionOracle:
    """Expose one scalar per pose and retain measured outcomes for budgeted reporting."""

    def __init__(self, batch, editor, baseline, anchor_logp, *, ablation="none", training=False,
                 kl_penalty=DEFAULT_KL_PENALTY):
        self.batch, self.editor, self.baseline, self.anchor_logp = batch, editor, baseline, anchor_logp
        self.ablation, self.training = ablation, training
        self.kl_penalty = kl_penalty
        self.history = []

    def __call__(self, poses):
        score = self.batch.measure(self.editor, poses, self.anchor_logp)
        gold = self.batch.gold
        fitness = (objective(score, self.baseline, gold, self.ablation) if self.training else
                   verifier_score(score, self.baseline, gold, self.kl_penalty))
        self.history.append((fitness, score))
        return fitness

    def selected(self, budget):
        if not 1 <= budget <= len(self.history):
            raise ValueError("Budget has not been observed")
        history = self.history[:budget]
        start = torch.zeros_like(history[0][0])
        fitness = torch.stack([start, *(item[0] for item in history)])
        lanes = torch.arange(start.numel(), device=start.device)
        index = fitness.argmax(0)
        nll = torch.stack([self.baseline.nll.expand(start.numel(), -1), *(item.nll for _, item in history)])
        kl = torch.stack([start, *(item.kl for _, item in history)])
        return Score(nll[index, lanes], kl[index, lanes])


@dataclass(frozen=True)
class NoisePlan:
    perturbations: torch.Tensor  # [budget, trials, modules, rank]
    gates: torch.Tensor  # [budget, trials, modules]

    @classmethod
    def draw(cls, steps, trials, shape, generator, paired=False):
        eps = torch.randn(steps, trials, *shape, device=generator.device, generator=generator)
        u = torch.rand(steps, trials, shape[0], device=generator.device, generator=generator)
        gates = -(-u.clamp(1e-6, 1. - 1e-6).log()).log()
        if paired:
            eps, gates = torch.cat((eps, eps), dim=1), torch.cat((gates, gates), dim=1)
        return cls(eps, gates)


@dataclass(frozen=True)
class Rollout:
    first_score: torch.Tensor
    best_score: torch.Tensor
    best_pose: torch.Tensor


class DecentralizedController:
    """Shared multiplicative policy over local features and feedback traces."""

    DYNAMIC = 4
    HIDDEN = 16
    OUTPUT = 5
    SHAPES = ((FEATURES + DYNAMIC, HIDDEN), (1, HIDDEN),
              (FEATURES + DYNAMIC, HIDDEN), (1, HIDDEN), (HIDDEN, OUTPUT), (1, OUTPUT))
    SIZES = tuple(math.prod(shape) for shape in SHAPES)
    NUM_PARAMS = sum(SIZES)

    def __init__(self, active_fraction=ACTIVE_FRACTION, ablation="none"):
        if not 0. < active_fraction <= 1. or ablation not in ABLATIONS:
            raise ValueError("Invalid exploration settings")
        self.active_fraction = active_fraction
        self.ablation = ablation

    @classmethod
    def initialize(cls, generator):
        theta = .08 * torch.randn(cls.NUM_PARAMS, device=generator.device, generator=generator)
        for bias in cls.unpack(theta)[1::2]:
            bias.zero_()
        return theta

    @classmethod
    def unpack(cls, theta):
        return tuple(b.reshape(-1, *shape) for b, shape in zip(theta.reshape(-1, cls.NUM_PARAMS).split(cls.SIZES, 1),
                                                              cls.SHAPES))

    @staticmethod
    def _policy(features, dynamic, weights):
        x = torch.cat((features, dynamic), dim=-1)
        inputs = x.flatten(1, 2)
        w_u, b_u, w_v, b_v, w_o, b_o = weights
        hidden = (inputs.bmm(w_u) + b_u).tanh() * (inputs.bmm(w_v) + b_v).tanh()
        return (hidden.bmm(w_o) + b_o).reshape(*x.shape[:3], -1).unbind(-1)

    @torch.no_grad()
    def reflex(self, features, theta):
        if features.ndim != 3 or features.shape[-1] != FEATURES:
            raise ValueError(f"Expected local features (modules, rank, {FEATURES})")
        weights = self.unpack(theta)
        shape = (len(weights[0]), *features.shape[:2])
        f = features.expand(*shape, FEATURES)
        initial = self._policy(f, f.new_zeros(*shape, self.DYNAMIC), weights)[0]
        return .35 * initial.tanh()

    @torch.no_grad()
    def rollout(self, features, theta, noise, feedback):
        weights = self.unpack(theta)
        proposal = self.reflex(features, theta)
        num_modules = features.shape[0]
        k = max(1, min(num_modules, round(self.active_fraction * num_modules)))
        features = features.expand(*proposal.shape, FEATURES)
        best = torch.zeros_like(proposal)
        trace = torch.zeros_like(proposal)
        score = proposal.new_zeros(len(proposal))
        gain = score
        first = None
        use_sparse = self.ablation not in ("no-sparse-gating", "dense-no-credit")
        use_credit = self.ablation not in ("no-credit-trace", "dense-no-credit")
        for i, (eps, gumbel) in enumerate(zip(noise.perturbations, noise.gates)):
            if i:
                dynamic = torch.stack((best / LIMIT, trace, (gain[:, None, None] / .2).tanh().expand_as(best),
                                       torch.full_like(best, i / (i + 4.))), dim=-1)
                _, drift, sigma, gate, credit = self._policy(features, dynamic, weights)
                sigma = .08 + .72 * sigma.sigmoid()
                delta = .15 * drift.tanh() + sigma * eps
                if use_credit:
                    delta = delta + credit.sigmoid() * trace
                if use_sparse:
                    priority = gate.mean(-1) + (.75 * trace.abs().amax(-1) if use_credit else 0.) + .25 * gumbel
                    active = priority.topk(k, dim=1).indices
                    mask = torch.zeros_like(priority).scatter_(1, active, 1.)
                    delta = mask[..., None] * delta
                proposal = (best + delta).clamp(-LIMIT, LIMIT)
            observed = feedback(proposal)
            first = observed if first is None else first
            gain = observed - score
            if use_credit:
                trace = .8 * trace + .2 * (proposal - best) * (gain[:, None, None] / .2).tanh()
            best = torch.where((gain > 0.)[:, None, None], proposal, best)
            score = torch.maximum(score, observed)
        if first is None:
            raise ValueError("A feedback rollout requires at least one step")
        return Rollout(first, score, best)


@torch.no_grad()
def elitist_es(feedback, noise, radius):
    if not len(noise) or not math.isfinite(radius) or radius <= 0.:
        raise ValueError("Elitist (1+1)-ES needs a positive budget and radius")
    best = torch.zeros_like(noise[0])
    score = best.new_zeros(len(best))
    for eps in noise:
        proposal = (best + radius * eps).clamp(-LIMIT, LIMIT)
        observed = feedback(proposal)
        best = torch.where((observed > score)[:, None, None], proposal, best)
        score = torch.maximum(score, observed)
    return best, score


@torch.no_grad()
def two_point_spsa(feedback, noise, step, perturb):
    if not len(noise) or len(noise) % 2:
        raise ValueError("Two-Point SPSA needs a positive, even forward budget")
    if not 0. < perturb < LIMIT or not math.isfinite(step) or not 0. < step:
        raise ValueError("Invalid SPSA step or perturbation")
    center = torch.zeros_like(noise[0])
    best, best_score = center, center.new_zeros(len(center))
    for eps in noise[::2]:
        direction = torch.where(eps >= 0., 1., -1.)
        plus_pose, minus_pose = center + perturb * direction, center - perturb * direction
        plus, minus = feedback(plus_pose), feedback(minus_pose)
        for proposal, observed in ((plus_pose, plus), (minus_pose, minus)):
            best = torch.where((observed > best_score)[:, None, None], proposal, best)
            best_score = torch.maximum(best_score, observed)
        gain = (plus - minus)[:, None, None] / (2. * perturb)
        center = (center + step * gain * direction).clamp(perturb - LIMIT, LIMIT - perturb)
    return best, best_score


@dataclass(frozen=True)
class TrainSettings:
    seed: int = 42
    order_seed: int = 2026
    pop_pairs: int = 12
    problems_per_gen: int = 5
    steps: int = 6
    eval_every: int = 10
    sigma: float = .05
    lr: float = .02
    weight_decay: float = .005
    active_fraction: float = ACTIVE_FRACTION
    pose_batch: int = POSE_BATCH
    ablation: str = "none"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-smoke-test", action="store_true")
    parser.add_argument("--bank-dir", type=Path, help="Directory of indexed contrastive JSONL banks")
    parser.add_argument("--model-dir", type=Path, help="Pinned MiniCPM5-1B model snapshot")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out-dir", type=Path, default=Path("results/dwc_v21_seed42"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--generations", type=int, default=250)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--train-per-bank", type=int, default=TRAIN_PER_BANK)
    parser.add_argument("--holdout-per-bank", type=int, default=HOLDOUT_PER_BANK)
    parser.add_argument("--tune-per-bank", type=int, default=TUNE_PER_BANK)
    for name, default in asdict(TrainSettings()).items():
        choices = {"choices": ABLATIONS} if name == "ablation" else {}
        parser.add_argument(f"--{name.replace('_', '-')}", type=type(default), default=default, **choices)
    args = parser.parse_args(argv)
    if any(getattr(args, name) <= 0 for name in (
        "generations", "max_length", "train_per_bank", "holdout_per_bank", "tune_per_bank", "pop_pairs",
        "problems_per_gen", "steps", "eval_every", "pose_batch",
    )):
        parser.error("Counts must be positive")
    if not 0. < args.active_fraction <= 1.:
        parser.error("--active-fraction must be in (0, 1]")
    if any(not math.isfinite(x) or x <= 0. for x in (args.lr, args.sigma)):
        parser.error("Adam LR and ES sigma must be finite and positive")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0.:
        parser.error("Adam weight decay must be finite and nonnegative")
    return args


def main(argv=None):
    if __package__:
        from .dwc_v2_training import run
    else:
        from dwc_v2_training import run
    return run(parse_args(argv))


if __name__ == "__main__":
    main()

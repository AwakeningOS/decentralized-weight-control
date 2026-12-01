"""Prompt-only DWC-v2.1 bases for frozen decoder architectures.

The shared readout provides directions in residual coordinates. For the transfer
architectures, the pullback is exact from a decoder layer's last-token output
to each projection's last-token output, holding the layer input and earlier
projection outputs fixed. Transport from the top of the network to that layer
is the same shared-direction approximation used by DWC-v2.1.
"""

from contextlib import ExitStack
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .dwc_v2_controller import (ABLATIONS, RANK, ROLES, LinearBasis, LocalBasis, PredictiveContrastBasis,
                                linear_product, orthogonal_axes, prompt_axes, rotate_half, unit)


@dataclass(frozen=True)
class ScaledReadout:
    head: nn.Linear
    divisor: float

    @property
    def weight(self):
        return self.head.weight

    def __call__(self, hidden):
        return self.head(hidden) / self.divisor


@dataclass(frozen=True)
class TextDecoder:
    """Text backbone and native readout in the interface used by DecisionBatch."""

    model: nn.Module
    lm_head: nn.Linear | ScaledReadout

    @classmethod
    def from_model(cls, model):
        family = model.config.model_type
        backbone = model.model.language_model if family == "qwen3_5" else model.model
        head = model.lm_head
        if family == "granite":
            head = ScaledReadout(head, model.config.logits_scaling)
        return cls(backbone, head)


@dataclass(frozen=True)
class Projection:
    role: str
    module: nn.Linear
    rows: slice | None = None  # Contiguous output rows of a packed projection.
    history: int | None = 1  # Keep this many output positions, or the entire prompt.

    def select(self, tensor):
        return tensor if self.rows is None else tensor[self.rows]


@dataclass(frozen=True)
class Layer:
    module: nn.Module
    mixer: nn.Module
    kind: str
    mixer_projections: tuple[Projection, ...]
    mlp_projections: tuple[Projection, ...]
    mlp_norm: nn.Module
    post_mixer_norm: nn.Module | None = None
    post_mlp_norm: nn.Module | None = None
    multiplier: float = 1.
    norm_offset: float = 0.

    @property
    def projections(self):
        return self.mixer_projections + self.mlp_projections


def attention_projections(attention, *, separate_gate=False):
    window = getattr(attention, "sliding_window", None)
    projections = (Projection("q_proj", attention.q_proj),
                   Projection("k_proj", attention.k_proj, history=window),
                   Projection("v_proj", attention.v_proj, history=window),
                   Projection("o_proj", attention.o_proj))
    if separate_gate:
        projections += (Projection("gate_proj", attention.gate_proj),)
    return projections


def delta_projections(mixer):
    # Q/K/V occupy independent contiguous blocks of the same linear output.
    k = mixer.key_dim
    qkv = (Projection("q_proj", mixer.in_proj_qkv, slice(0, k), None),
           Projection("k_proj", mixer.in_proj_qkv, slice(k, 2 * k), None),
           Projection("v_proj", mixer.in_proj_qkv, slice(2 * k, None), None))
    return (*qkv, Projection("o_proj", mixer.out_proj), Projection("gate_proj", mixer.in_proj_z),
            Projection("gate_proj", mixer.in_proj_b, history=None),
            Projection("gate_proj", mixer.in_proj_a, history=None))


def conv_projections(mixer):
    # Packed order is write gate B, read gate C, and content x. The controller
    # sees them in read, write, content order, like Q, K, and V.
    d = mixer.out_proj.in_features
    history = mixer.conv_kernel_size
    return (Projection("q_proj", mixer.in_proj, slice(d, 2 * d), history),
            Projection("k_proj", mixer.in_proj, slice(0, d), history),
            Projection("v_proj", mixer.in_proj, slice(2 * d, None), history),
            Projection("o_proj", mixer.out_proj))


def describe_layer(layer, family):
    if family == "lfm3":
        mlp = layer.feed_forward
        mlp_projections = tuple(Projection(role, module) for role, module in zip(ROLES[4:], (mlp.w1, mlp.w3, mlp.w2)))
        mixer = layer.self_attn if layer.is_attention_layer else layer.conv
        mix = attention_projections(mixer, separate_gate=True) if layer.is_attention_layer else conv_projections(mixer)
        return Layer(layer, mixer, "lfm_attention" if layer.is_attention_layer else "conv", mix, mlp_projections,
                     layer.ffn_norm, getattr(layer, "post_operator_norm", None), getattr(layer, "post_ffn_norm", None))

    mlp = tuple(Projection(role, getattr(layer.mlp, role)) for role in ROLES[4:])
    if family == "granite":
        return Layer(layer, layer.self_attn, "granite_attention", attention_projections(layer.self_attn), mlp,
                     layer.post_attention_layernorm, multiplier=layer.residual_multiplier)
    if layer.block_type == "linear_attention":
        return Layer(layer, layer.linear_attn, "delta", delta_projections(layer.linear_attn), mlp,
                     layer.post_attention_layernorm, norm_offset=1.)
    if layer.block_type == "full_attention":
        return Layer(layer, layer.self_attn, "qwen_attention", attention_projections(layer.self_attn), mlp,
                     layer.post_attention_layernorm, norm_offset=1.)
    raise ValueError(f"Unsupported Qwen3.5 layer type: {layer.block_type}")


@dataclass
class LayerObservation:
    projections: dict[nn.Linear, tuple[torch.Tensor, torch.Tensor]]
    residual: torch.Tensor | None = None
    mlp_input: torch.Tensor | None = None
    position: tuple[torch.Tensor, torch.Tensor] | None = None
    delta_core: torch.Tensor | None = None

    def tail(self, projection):
        return self.projections[projection][1][-1].float()


def observe_layer(hooks, layer):
    observed = LayerObservation({})

    def save_input(attribute):
        def observe(_, args, kwargs):
            x = args[0] if args else kwargs["hidden_states"]
            setattr(observed, attribute, x[0, -1].float().clone())
        return observe

    def observe_position(_, _args, kwargs):
        observed.position = kwargs["position_embeddings"]

    def observe_delta_core(_, args):
        # Native gated RMSNorm receives flattened [positions * heads, head_dim].
        observed.delta_core = args[0][-layer.mixer.num_v_heads:].float().clone()

    def probe(history):
        def observe(module, args, output):
            y = output[0] if history is None else output[0, -history:]
            observed.projections[module] = (args[0][0, -16:].float().clone(), y.clone())
        return observe

    hooks.callback(layer.module.register_forward_pre_hook(save_input("residual"), with_kwargs=True).remove)
    hooks.callback(layer.mlp_norm.register_forward_pre_hook(save_input("mlp_input"), with_kwargs=True).remove)
    if layer.kind == "delta":
        hooks.callback(layer.mixer.norm.register_forward_pre_hook(observe_delta_core).remove)
    elif layer.kind != "conv":
        hooks.callback(layer.mixer.register_forward_pre_hook(observe_position, with_kwargs=True).remove)
    for module, history in {p.module: p.history for p in layer.projections}.items():
        hooks.callback(module.register_forward_hook(probe(history)).remove)
    return observed


def rms_pullback(norm, x, directions, *, offset=0.):
    """Transpose Jacobian of RMSNorm over the last dimension of x."""
    eps = norm.variance_epsilon if hasattr(norm, "variance_epsilon") else norm.eps
    gain = norm.weight.float() + offset
    inv = (x.square().mean(-1, keepdim=True) + eps).rsqrt()
    normalized = (x * inv).unsqueeze(-1)
    g = directions * gain[:, None]
    return (g - normalized * (normalized * g).mean(-2, keepdim=True)) * inv.unsqueeze(-1)


def silu_derivative(x):
    sigmoid = x.sigmoid()
    return sigmoid * (1. + x * (1. - sigmoid))


def rope_forward(x, cos, sin):
    # Qwen supplies only the rotated prefix; LFM3 supplies full-head phases,
    # including zero phases for its unrotated channels in global attention.
    width = cos.size(-1)
    rotated, rest = x[..., :width], x[..., width:]
    return torch.cat((rotated * cos + rotate_half(rotated) * sin, rest), dim=-1)


def rope_pullback(g, cos, sin):
    width = cos.numel()
    rotated, rest = g[..., :width, :], g[..., width:, :]
    return torch.cat((rotated * cos[:, None] - rotate_half(rotated * sin[:, None], dim=-2), rest), dim=-2)


def attention_output_pullbacks(layer, observed, target):
    """Last-position GQA pullbacks, including local gating and Q/K normalization."""
    a = layer.mixer
    d, groups = a.head_dim, a.num_key_value_groups
    k_raw, v = (observed.projections[m][1].reshape(-1, m.out_features // d, d) for m in (a.k_proj, a.v_proj))
    heads = k_raw.shape[1]
    q_raw = observed.projections[a.q_proj][1][-1].reshape(heads, groups, -1)
    qwen, lfm = layer.kind == "qwen_attention", layer.kind == "lfm_attention"
    if qwen:
        q_raw, gate = q_raw.split(d, dim=-1)
    elif lfm:
        gate = observed.tail(a.gate_proj).reshape(heads, groups, 1)
    if qwen or lfm:
        q = a.q_norm(q_raw).float()
        k = a.k_norm(k_raw).float()
    else:
        q, k = q_raw.float(), k_raw.float()
    v = v.float()

    cos, sin = (phase[0, -len(k):].float() for phase in observed.position)
    q_rot = rope_forward(q, cos[-1], sin[-1])
    k_rot = rope_forward(k, cos[:, None, :], sin[:, None, :])
    p = (torch.einsum("hgd,thd->hgt", q_rot, k_rot) * a.scaling).softmax(-1)
    upstream = linear_product(a.o_proj.weight.T, target).reshape(heads, groups, d, -1)
    if qwen or lfm:
        s = gate.float().sigmoid()
        ungated = torch.einsum("hgt,thd->hgd", p, v)
        gate_grad = (ungated * s * (1. - s)).unsqueeze(-1) * upstream
        upstream = upstream * s.unsqueeze(-1)

    value_score = torch.einsum("thd,hgdc->hgtc", v, upstream)
    score_grad = p[..., None] * (value_score - (p[..., None] * value_score).sum(2, keepdim=True))
    q_grad = torch.einsum("hgtc,thd->hgdc", score_grad, k_rot) * a.scaling
    k_grad = torch.einsum("hgc,hgd->hdc", score_grad[:, :, -1], q_rot) * a.scaling
    v_grad = torch.einsum("hg,hgdc->hdc", p[:, :, -1], upstream)
    q_grad, k_grad = (rope_pullback(g, cos[-1], sin[-1]) for g in (q_grad, k_grad))
    if qwen or lfm:
        q_grad = rms_pullback(a.q_norm, q_raw.float(), q_grad, offset=layer.norm_offset)
        k_grad = rms_pullback(a.k_norm, k_raw[-1].float(), k_grad, offset=layer.norm_offset)
    if qwen:
        # Q and the elementwise readout gate are interleaved by query head.
        q_grad = torch.cat((q_grad, gate_grad), dim=-2)
    result = {m: g.reshape(m.out_features, -1) for m, g in zip((a.q_proj, a.k_proj, a.v_proj), (q_grad, k_grad, v_grad))}
    if lfm:
        result[a.gate_proj] = gate_grad.sum(-2).reshape(a.gate_proj.out_features, -1)
    return {**result, a.o_proj: target}


def conv_output_pullbacks(mixer, observed, target):
    packed = observed.projections[mixer.in_proj][1]
    b, c, x = packed.chunk(3, dim=-1)
    weights = mixer.conv.weight[:, 0].float()
    conv = ((b * x).float().T * weights[:, -len(packed):]).sum(-1)
    if mixer.conv.bias is not None:
        conv = conv + mixer.conv.bias.float()
    upstream = linear_product(mixer.out_proj.weight.T, target)
    write = (weights[:, -1] * c[-1].float())[:, None] * upstream
    packed_grad = torch.cat((x[-1].float()[:, None] * write, conv[:, None] * upstream, b[-1].float()[:, None] * write))
    return {mixer.in_proj: packed_grad, mixer.out_proj: target}


def l2_pullback(x, direction):
    inv = (x.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
    z = (x * inv).unsqueeze(-1)
    return (direction - z * (z * direction).sum(-2, keepdim=True)) * inv.unsqueeze(-1)


def delta_output_pullbacks(mixer, observed, target):
    """Differentiate the final gated delta update with the prefix state held fixed."""
    raw = observed.projections[mixer.in_proj_qkv][1]
    conv = mixer.conv1d
    preactivation = F.conv1d(raw.T[None], conv.weight, conv.bias, padding=conv.padding, groups=conv.groups)
    preactivation = preactivation[0, :, :len(raw)].T
    heads, head_k, head_v = mixer.num_v_heads, mixer.head_k_dim, mixer.head_v_dim
    groups = heads // mixer.num_k_heads
    q, k, v = F.silu(preactivation).split((mixer.key_dim, mixer.key_dim, mixer.value_dim), dim=-1)
    q, k = (x.reshape(len(raw), mixer.num_k_heads, head_k).repeat_interleave(groups, dim=1) for x in (q, k))
    v = v.reshape(len(raw), heads, head_v)
    a = observed.projections[mixer.in_proj_a][1].float() + mixer.dt_bias.float()
    b = observed.projections[mixer.in_proj_b][1]
    alpha = -mixer.A_log.float().exp()
    log_decay, beta = alpha * F.softplus(a), b.sigmoid()
    if len(raw) > 1:
        # The native prefill kernel also returns the state when asked. Only the
        # local prefix recurrence is replayed, using the observed mixer inputs.
        _, previous = mixer.chunk_gated_delta_rule(
            *(x[None, :-1].contiguous() for x in (q, k, v)), g=log_decay[None, :-1].contiguous(),
            beta=beta[None, :-1].contiguous(), initial_state=None, output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        previous = previous[0].float()
    else:
        previous = a.new_zeros(heads, head_k, head_v)

    q_raw, k_raw, v = q[-1].float(), k[-1].float(), v[-1].float()
    q_scale = head_k ** -.5
    q = q_raw * (q_raw.square().sum(-1, keepdim=True) + 1e-6).rsqrt() * q_scale
    k = k_raw * (k_raw.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
    decayed = previous * log_decay[-1].exp()[:, None, None]
    memory = torch.einsum("hkv,hk->hv", decayed, k)
    beta = beta[-1].float()
    innovation = v - memory
    updated = decayed + k[:, :, None] * (beta[:, None] * innovation)[:, None, :]

    # The output mixes only the same head's RMS-normalized core and SiLU(z).
    norm, core = mixer.norm, observed.delta_core
    z = observed.tail(mixer.in_proj_z).reshape_as(core)
    upstream = linear_product(mixer.out_proj.weight.T, target).reshape(heads, head_v, -1)
    core_grad = rms_pullback(norm, core, F.silu(z).unsqueeze(-1) * upstream)
    eps = norm.variance_epsilon if hasattr(norm, "variance_epsilon") else norm.eps
    normalized = norm.weight.float() * core * (core.square().mean(-1, keepdim=True) + eps).rsqrt()
    z_grad = (normalized * silu_derivative(z)).unsqueeze(-1) * upstream

    # State update: S = A + k [beta * (v - A^T k)]^T, A = exp(g) * S_previous.
    update_grad = (q * k).sum(-1)[:, None, None] * core_grad
    v_grad = beta[:, None, None] * update_grad
    beta_grad = (innovation.unsqueeze(-1) * update_grad).sum(1)
    decay_grad = (torch.einsum("hkv,hk->hv", decayed, q).unsqueeze(-1) * core_grad
                  - memory.unsqueeze(-1) * v_grad).sum(1)
    q_grad = torch.einsum("hkv,hvc->hkc", updated, core_grad)
    k_grad = q.unsqueeze(-1) * (beta[:, None] * (innovation.unsqueeze(-1) * core_grad).sum(1)).unsqueeze(1)
    k_grad = k_grad - torch.einsum("hkv,hvc->hkc", decayed, v_grad)
    grouped_shape = (mixer.num_k_heads, groups, head_k, target.size(-1))
    q_grad = l2_pullback(q_raw, q_scale * q_grad).reshape(grouped_shape).sum(1)
    k_grad = l2_pullback(k_raw, k_grad).reshape(grouped_shape).sum(1)
    packed = torch.cat(tuple(g.flatten(0, 1) for g in (q_grad, k_grad, v_grad)))
    packed = (silu_derivative(preactivation[-1].float()) * conv.weight[:, 0, -1].float())[:, None] * packed
    return {mixer.in_proj_qkv: packed, mixer.out_proj: target, mixer.in_proj_z: z_grad.flatten(0, 1),
            mixer.in_proj_b: (beta * (1. - beta))[:, None] * beta_grad,
            mixer.in_proj_a: (alpha * a[-1].sigmoid())[:, None] * decay_grad}


def layer_pullbacks(layer, observed, target):
    gate, up, down = (p.module for p in layer.mlp_projections)
    down_grad = target * layer.multiplier
    if layer.post_mlp_norm is not None:
        down_grad = rms_pullback(layer.post_mlp_norm, observed.tail(down), down_grad)
    latent = linear_product(down.weight.T, down_grad)
    g = observed.tail(gate)
    gate_grad = (silu_derivative(g) * observed.tail(up))[:, None] * latent
    up_grad = F.silu(g)[:, None] * latent

    # The mixer's residual addition also feeds the pre-MLP normalization.
    mlp_input_grad = linear_product(gate.weight.T, gate_grad) + linear_product(up.weight.T, up_grad)
    upstream = target + rms_pullback(layer.mlp_norm, observed.mlp_input, mlp_input_grad, offset=layer.norm_offset)
    upstream = upstream * layer.multiplier
    if layer.post_mixer_norm is not None:
        output = layer.mixer_projections[3].module
        upstream = rms_pullback(layer.post_mixer_norm, observed.tail(output), upstream)
    if layer.kind == "delta":
        mix = delta_output_pullbacks(layer.mixer, observed, upstream)
    elif layer.kind == "conv":
        mix = conv_output_pullbacks(layer.mixer, observed, upstream)
    else:
        mix = attention_output_pullbacks(layer, observed, upstream)
    return {**mix, gate: gate_grad, up: up_grad, down: down_grad}


def projection_basis(projection, observed, pullback, scale, depth, entropy, gap, ablation):
    module = projection.module
    x = observed.projections[module][0]
    tail = unit(projection.select(observed.tail(module)))
    v = prompt_axes(x)
    decision_axis = v.sum(dim=1, keepdim=True) / math.sqrt(RANK)
    mapped = linear_product(projection.select(module.weight), torch.cat((decision_axis, v), dim=1))
    gain, mapped_axes = mapped[:, :1], mapped[:, 1:]
    pullback = projection.select(pullback)
    u = unit(mapped_axes) if ablation == "gain-only" else orthogonal_axes(torch.cat((gain, pullback[:, :2]), dim=1))
    reference = gain.norm().maximum((.1 * scale).clamp_min(1e-5))
    role_features = x.new_zeros(RANK, len(ROLES))
    role_features[:, ROLES.index(projection.role)] = 1.
    input_rms = (x @ v).square().mean(0).sqrt() / x.square().mean().sqrt().clamp_min(1e-6)
    static = torch.stack((
        x.new_full((RANK,), depth), x.new_tensor((-1., 0., 1.)), input_rms.log1p().tanh(),
        (mapped_axes.norm(dim=0) / scale.clamp_min(1e-6)).log1p().tanh(), (tail @ u).clamp(-1, 1),
        (tail @ unit(pullback[:, 0])).expand(RANK).clamp(-1, 1),
        (tail @ unit(pullback[:, 2])).expand(RANK).clamp(-1, 1), entropy.expand(RANK), gap.expand(RANK),
    ), dim=1)
    if ablation == "no-predictive-sensors":
        static[:, [4, 5, 7, 8]] = 0.
    if projection.rows is not None:
        # DWC's functional edit still addresses the native linear module.
        # Zero extension makes the independent edits touch disjoint outputs.
        full = u.new_zeros((module.out_features, RANK))
        full[projection.rows] = u
        u = full
    return LinearBasis(module, u, v, (.14 * reference).expand(RANK)), torch.cat((role_features, static), dim=1)


class UniversalContrastBasis:
    """A prompt-only provider for the schema-3 DWC-v2.1 controller."""

    @torch.no_grad()
    def __init__(self, model, ablation="none"):
        family = model.config.model_type
        if ablation not in ABLATIONS:
            raise ValueError(f"Unknown ablation: {ablation}")
        self.decoder = TextDecoder.from_model(model.eval().requires_grad_(False))
        self.ablation = ablation
        self.reference = PredictiveContrastBasis(model, ablation) if family in ("llama", "qwen2") else None
        if self.reference is not None:
            return
        if family not in ("granite", "qwen3_5", "qwen3_5_text", "lfm3"):
            raise ValueError(f"Unsupported decoder family: {family}")
        self.layers = tuple(describe_layer(layer, family) for layer in self.decoder.model.layers)
        self.final_norm = self.decoder.model.embedding_norm if family == "lfm3" else self.decoder.model.norm
        self.norm_offset = 1. if family in ("qwen3_5", "qwen3_5_text") else 0.
        if not self.layers or any(not isinstance(p.module, nn.Linear) or min(p.select(p.module.weight).shape) < RANK
                                  for layer in self.layers for p in layer.projections):
            raise ValueError("Expected nonempty decoder layers with rank-3-capable linear projections")
        self.weight_scales = tuple(tuple(
            torch.linalg.vector_norm(p.select(p.module.weight), dtype=torch.float32) / math.sqrt(p.module.in_features)
            for p in layer.projections
        ) for layer in self.layers)

    def _observe(self, prompt_ids):
        final = []

        def norm_input(_, args):
            final.append(args[0][0, -1].float().clone())

        with ExitStack() as hooks:
            hooks.callback(self.final_norm.register_forward_pre_hook(norm_input).remove)
            observed = tuple(observe_layer(hooks, layer) for layer in self.layers)
            hidden = self.decoder.model(input_ids=prompt_ids, use_cache=False).last_hidden_state
        return hidden[0, -1], final[0], observed

    @torch.no_grad()
    def capture(self, prompt_ids: torch.Tensor, *, choice_tokens: tuple[int, ...] = ()) -> LocalBasis:
        if self.reference is not None:
            return self.reference.capture(prompt_ids, choice_tokens=choice_tokens)
        if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1 or not prompt_ids.shape[1]:
            raise ValueError("Expected one nonempty unpadded prompt with shape (1, T)")
        head = self.decoder.lm_head
        vocab = head.weight.size(0)
        if choice_tokens and (len(set(choice_tokens)) != len(choice_tokens) or len(choice_tokens) < 2
                              or any(type(t) is not int or not 0 <= t < vocab for t in choice_tokens)):
            raise ValueError("Expected at least two distinct, in-vocabulary choice letters")
        hidden, final, observations = self._observe(prompt_ids)
        logits = head(hidden).float()
        if choice_tokens:
            indices = torch.tensor(choice_tokens, device=logits.device)
            values, order = logits[indices].sort(descending=True, stable=True)
            indices = indices[order]
        else:
            values, indices = logits.topk(min(8, vocab))
        rows = head.weight[indices].float()
        if isinstance(head, ScaledReadout):
            rows = rows / head.divisor
        contrasts = torch.stack((rows[0] - rows[1], rows[0] - values[1:].softmax(0) @ rows[1:]), dim=1)
        directions = unit(rms_pullback(self.final_norm, final, contrasts, offset=self.norm_offset))
        logp = logits.log_softmax(0)
        entropy = (-(logp.exp() * logp).sum() / math.log(vocab)).clamp(0, 1)
        gap = ((values[0] - values[1]) / 4.).tanh()
        axes, features = [], []
        for i, (layer, observed, scales) in enumerate(zip(self.layers, observations, self.weight_scales)):
            target = torch.cat((directions, unit(observed.residual)[:, None]), dim=1)
            pullbacks = layer_pullbacks(layer, observed, target)
            depth = 2. * i / max(1, len(self.layers) - 1) - 1.
            for projection, scale in zip(layer.projections, scales):
                axis, sensors = projection_basis(projection, observed, pullbacks[projection.module], scale,
                                                 depth, entropy, gap, self.ablation)
                axes.append(axis)
                features.append(sensors)
        return LocalBasis(tuple(axes), torch.stack(features))

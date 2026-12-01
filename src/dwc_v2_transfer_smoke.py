"""CPU finite differences and evaluation smoke tests on the pinned model classes."""

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
from itertools import islice
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from . import dwc_v2_controller as dwc
from .dwc_v2_architectures import ScaledReadout, UniversalContrastBasis, layer_pullbacks, rms_pullback
from .dwc_v2_data import MODELS, OFFICIAL, OFFICIAL_FORMATS, file_digest, official_examples, official_records, swag_examples
from .dwc_v2_smoke import assert_frozen
from .dwc_v2_training import SCHEMA, capture_prompt, read_checkpoint, save_checkpoint
from .eval_dwc_v2 import GUIDED_BASELINES, METRICS
from .eval_dwc_v2_transfer import (TRANSFER_MODELS, ModelRevision, TransferEvaluation, evaluate_benchmarks,
                                    load_assets, load_policies, load_tuning, model_factory, parse_args)


def tiny_model(key, spec, source, config):
    text = config.get_text_config()
    dims = dict(hidden_size=32, intermediate_size=48, num_hidden_layers=3, num_attention_heads=4,
                num_key_value_heads=2, head_dim=8, use_cache=False, initializer_range=.1)
    if key == "qwen3_5_2b":
        assert Counter(text.layer_types) == {"linear_attention": 18, "full_attention": 6}
        assert text.attn_output_gate and text.rope_parameters["partial_rotary_factor"] == .25
        dims.update(num_hidden_layers=4, head_dim=16, layer_types=text.layer_types[:4], linear_num_key_heads=2,
                    linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8)
        config.vision_config.update(dict(depth=1, hidden_size=32, intermediate_size=48, out_hidden_size=32,
                                         num_heads=4, num_position_embeddings=16))
    elif key == "lfm3_1_7b":
        assert Counter(text.layer_types) == {"conv": 13, "sliding_attention": 5, "full_attention": 6}
        assert text.use_sandwich_norm and text.conv_L_cache == 7 and text.sliding_window == 256
        assert text.rope_parameters["full_attention"]["partial_rotary_factor"] == .5
        assert text.rope_parameters["sliding_attention"].get("partial_rotary_factor", 1.) == 1.
        dims.update(layer_types=["conv", "sliding_attention", "full_attention"], sliding_window=4)
    elif key == "granite4_1_3b":
        assert text.num_hidden_layers == 40 and text.hidden_act == "silu"
        assert (text.embedding_multiplier, text.attention_multiplier, text.residual_multiplier, text.logits_scaling) == (
            12., .015625, .22, 10.,
        )
    else:
        dims.update(num_hidden_layers=2, head_dim=12, vocab_size=256, bos_token_id=0, eos_token_id=1, pad_token_id=1)
    text.update(dims)
    factory = model_factory(spec, config, source)
    constructor = factory._from_config if spec.modeling_files else factory.from_config
    model = constructor(config, dtype=torch.float32, attn_implementation="sdpa").eval()
    # Make normalization and the history-dependent decay derivative observable
    # with small weights and small sequences, including one repeated KV group.
    for module in model.modules():
        name = type(module).__name__
        if name == "Qwen3_5RMSNorm":
            module.weight.uniform_(-.20, .25)
        elif name.endswith("RMSNorm") or name == "Qwen3_5RMSNormGated":
            module.weight.uniform_(.75, 1.25)
        elif name == "Qwen3_5GatedDeltaNet":
            module.A_log.copy_(torch.linspace(-1.25, .20, module.num_v_heads))
            module.dt_bias.copy_(torch.linspace(-.80, .30, module.num_v_heads))
    return model


def assert_same_basis(a, b):
    assert torch.equal(a.features.contiguous().view(torch.uint8), b.features.contiguous().view(torch.uint8))
    for first, second in zip(a.axes, b.axes, strict=True):
        assert first.module is second.module
        for name in ("u", "v", "scale"):
            left, right = (getattr(axis, name).contiguous().view(torch.uint8) for axis in (first, second))
            assert torch.equal(left, right), name


def check_legacy_identity(model):
    for dtype in (torch.float32, torch.bfloat16):
        model.to(dtype=dtype)
        original = {key: t.clone() for key, t in model.state_dict().items()}
        for ablation in dwc.ABLATIONS:
            reference = dwc.PredictiveContrastBasis(model, ablation)
            provider = UniversalContrastBasis(model, ablation)
            for prompt in (torch.tensor([[3]]), torch.arange(3, 23)[None]):
                for choices in ((), (22, 23, 24)):
                    assert_same_basis(reference.capture(prompt, choice_tokens=choices),
                                      provider.capture(prompt, choice_tokens=choices))
        assert_frozen(model, original)
    print("PASS MiniCPM5-1B configuration and native Llama class: bitwise bases in FP32 and BF16", flush=True)


def check_tokenizer(tokenizer, vocab):
    totals = dict.fromkeys(OFFICIAL_FORMATS, 0)
    boundary_changes = 0
    for benchmark, (count, _) in OFFICIAL.items():
        continuation, letter = (list(official_examples(tokenizer, benchmark, fmt)) for fmt in OFFICIAL_FORMATS)
        for fmt, entries in zip(OFFICIAL_FORMATS, (continuation, letter), strict=True):
            assert len(entries) == count
            totals[fmt] += len(entries)
            boundary_changes += sum(changed for _, changed in entries)
            for row, _ in entries:
                assert all(0 <= t < vocab for seq in row.sequences for t in seq)
        for (cont, _), (mc, _), (qid, _, gold, letters) in zip(continuation, letter,
                                                              official_records(benchmark, "mc_letter"), strict=True):
            assert (cont.id, cont.gold) == (mc.id, mc.gold) == (qid, gold)
            assert not cont.choice_tokens and len(mc.choice_tokens) == len(cont.sequences) == len(letters)
            assert tuple(tokenizer.decode([t], clean_up_tokenization_spaces=False) for t in mc.choice_tokens) == letters
    assert set(totals.values()) == {2672}
    swag = tuple(swag_examples(tokenizer))
    assert len(swag) == 20 and all(0 <= t < vocab for row in swag for seq in row.sequences for t in seq)
    return totals, boundary_changes


def check_axes(provider, observations, basis):
    projections = [(p, observed) for layer, observed in zip(provider.layers, observations) for p in layer.projections]
    features = basis.features
    assert features.shape == (len(projections), dwc.RANK, dwc.FEATURES)
    assert torch.isfinite(features).all() and features.abs().max() <= 1.
    identity = torch.eye(dwc.RANK)
    for idx, ((projection, observed), axis) in enumerate(zip(projections, basis.axes, strict=True)):
        assert projection.module is axis.module
        x = observed.projections[axis.module][0][-1]
        expected = (x.norm() / math.sqrt(dwc.RANK)).expand(dwc.RANK)
        torch.testing.assert_close(x @ axis.v, expected, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(axis.v.T @ axis.v, identity, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(axis.u.T @ axis.u, identity, atol=2e-6, rtol=2e-6)
        assert (features[idx, :, :len(dwc.ROLES)].sum(-1) == 1).all()
        assert (features[idx, :, dwc.ROLES.index(projection.role)] == 1).all()
        if projection.rows is not None:
            assert axis.u.count_nonzero() == axis.u[projection.rows].count_nonzero()


def finite_difference(layer, args, kwargs, projection, analytic, target, rng):
    # Test output perturbations with the real layer's mask, position tensors,
    # and earlier tokens. The last-token derivative can be checked independently
    # of the policy and of the choice of input axis.
    local = projection.select(analytic)
    random_probe = dwc.unit(torch.randn(local.shape[0], generator=rng))
    probes = (random_probe, dwc.unit(local[:, 0]), dwc.unit(local[:, 1]), dwc.unit(local[:, 2]))
    max_error = 0.
    for probe in probes:
        def centered(step):
            shift = step * probe

            def perturb(_, _args, output):
                result = output.clone()
                projection.select(result[0, -1]).add_(shift)
                return result

            with projection.module.register_forward_hook(perturb):
                plus = layer.module(*args, **kwargs)[0, -1]
                shift = -shift
                minus = layer.module(*args, **kwargs)[0, -1]
            return ((plus - minus) / (2 * step)) @ target

        # Two centered differences remove the leading h^2 error while keeping
        # the layer-output differences above the noise floor of native FP32.
        coarse, fine = centered(.004), centered(.002)
        measured = fine + (fine - coarse) / 3.
        expected = probe @ local
        torch.testing.assert_close(measured, expected, atol=2e-4, rtol=3e-3,
                                   msg=lambda msg: f"{layer.kind} {projection.role}: {msg}")
        max_error = max(max_error, (measured - expected).abs().max().item())
    return max_error


def check_pullbacks(model, provider, prompt):
    args_by_layer = {}

    def remember(module, args, kwargs):
        args_by_layer[module] = args, kwargs

    with ExitStack() as hooks:
        for layer in provider.layers:
            hooks.callback(layer.module.register_forward_pre_hook(remember, with_kwargs=True).remove)
        hidden, residual, observations = provider._observe(prompt)
    rng = torch.Generator().manual_seed(19)
    target = dwc.unit(torch.randn(len(hidden), dwc.RANK, generator=rng))
    head = provider.decoder.lm_head
    actual = model(input_ids=prompt, use_cache=False, logits_to_keep=1).logits[0, -1].float()
    torch.testing.assert_close(head(hidden).float(), actual, atol=1e-5, rtol=1e-5)
    expected_features = provider.capture(prompt).features[0, 0, -2:]
    logp = actual.log_softmax(0)
    top = actual.topk(2).values
    torch.testing.assert_close(expected_features, torch.stack((-(logp * logp.exp()).sum() / math.log(len(actual)),
                                                              ((top[0] - top[1]) / 4.).tanh())),
                               atol=1e-6, rtol=1e-6)
    tokens = torch.tensor([3, 4, 5])
    readout = head.weight[tokens].T.float()
    if isinstance(head, ScaledReadout):
        readout = readout / head.divisor
    gradient = rms_pullback(provider.final_norm, residual, readout, offset=provider.norm_offset)
    shift = .001 * target[:, 0]
    measured = (head(provider.final_norm(residual + shift)) - head(provider.final_norm(residual - shift)))[tokens] / .002
    torch.testing.assert_close(measured, target[:, 0] @ gradient, atol=2e-4, rtol=3e-3)

    errors = []
    for layer, obs in zip(provider.layers, observations):
        pullbacks = layer_pullbacks(layer, obs, target)
        args, kwargs = args_by_layer[layer.module]
        for projection in layer.projections:
            errors.append(finite_difference(layer, args, kwargs, projection, pullbacks[projection.module], target, rng))
    return len(errors), max(errors)


def hook_state(model):
    return [(tuple(m._forward_hooks), tuple(m._forward_pre_hooks)) for m in model.modules()]


def check_prompt_and_hooks(model, provider, tokenizer):
    continuation, letters = (next(official_examples(tokenizer, "arc_challenge", fmt))[0] for fmt in OFFICIAL_FORMATS)
    for row in (continuation, letters):
        original = capture_prompt(provider.decoder, provider, row)
        relabeled = replace(row, gold=(row.gold + 1) % len(row.sequences))
        assert_same_basis(original, capture_prompt(provider.decoder, provider, relabeled))
        if not row.mc_letter:
            altered = replace(row, sequences=tuple(row.prompt + (17 + choice,) for choice in range(len(row.sequences))))
            assert_same_basis(original, capture_prompt(provider.decoder, provider, altered))

    class ForwardError(RuntimeError):
        pass

    def fail(*_):
        raise ForwardError

    prompt = torch.arange(1, 10)[None]
    basis = provider.capture(prompt)
    module = basis.axes[-1].module
    original = hook_state(model)
    with module.register_forward_hook(fail):
        external = hook_state(model)
        try:
            provider.capture(prompt)
        except ForwardError:
            assert hook_state(model) == external
        else:
            raise AssertionError("Expected failing basis capture")
        try:
            with dwc.edit_basis(basis) as editor:
                editor.coefficients = torch.ones(1, *basis.features.shape[:2])
                provider.decoder.model(input_ids=prompt, use_cache=False)
        except ForwardError:
            assert hook_state(model) == external
        else:
            raise AssertionError("Expected failing model edit")
    assert hook_state(model) == original


def smoke_rows(suite, benchmark, fmt):
    examples = list(islice(official_examples(suite.tokenizer, benchmark, fmt), 8))
    # Guarantee a real frozen-model error without changing any gold labels.
    for i, (row, _) in enumerate(examples):
        batch = dwc.DecisionBatch(suite.model, row, suite.anchors, suite.padding)
        if not batch.clean()[0].correct(row.gold).item():
            return examples[:max(2, i + 1)], row
    raise AssertionError(f"The smoke initialization had no frozen error in {benchmark}/{fmt}")


def check_evaluation(key, model, tokenizer, checkpoint, temporary):
    device = torch.device("cpu")
    benchmark_names = ("arc_challenge", "openbookqa")
    for fmt in OFFICIAL_FORMATS:
        b0_reference = None
        for penalty in (.5, 0.):
            args = parse_args(["--model", key, "--checkpoint", f"dwc={checkpoint}", "--out-json", str(temporary / "result.json"),
                               "--prompt-format", fmt, "--kl-penalty", str(penalty), "--tier2-items", "1",
                               "--budgets", "2", "4", "--trials", "2", "--pose-batch", "1"])
            policies, metadata = load_policies(args.checkpoint, device)
            assert policies["dwc"][1].shape == (757,)
            tuning, _ = load_tuning(args, metadata)
            suite = TransferEvaluation(model, tokenizer, policies, tuning, args)
            subsets = {name: smoke_rows(suite, name, fmt) for name in benchmark_names}
            entries = {name: rows for name, (rows, _) in subsets.items()}
            calls = []

            def count(_, _args, kwargs):
                calls.append(kwargs["input_ids"].shape[0])

            with suite.model.model.register_forward_pre_hook(count, with_kwargs=True):
                pairs, pooled = evaluate_benchmarks(suite, entries)
            tier1 = [pairs[name]["tier1"]["per_item"] for name in benchmark_names]
            if b0_reference is None:
                b0_reference = tier1
            else:
                assert tier1 == b0_reference
            assert pooled["tier1_micro"]["items"] == sum(map(len, entries.values()))
            assert pooled["tier2_official"][4]["items"] == len(entries)
            expected_calls, expected_rows = 0, 0
            for name, (rows, wrong) in subsets.items():
                result = pairs[name]
                captures = len(rows) * len(suite.providers)
                assert result["prompt_forwards"] == captures
                assert result["clean_forwards"] == result["b0_forwards"] == len(rows)
                expected_calls += captures + 2 * len(rows)
                expected_rows += captures + 2 * sum(len(row.sequences) + len(suite.anchors) for row, _ in rows)
                seen_arms = {"dwc", *GUIDED_BASELINES}
                assert result["tier2_ledger_at_max_budget"].keys() == seen_arms
                for arm, ledger in result["tier2_ledger_at_max_budget"].items():
                    scored_rows = 8 * (len(wrong.sequences) + len(suite.anchors))
                    assert ledger == dict(scored_poses=8, backbone_forwards=8, backbone_rows=scored_rows)
                    expected_calls += 8
                    expected_rows += scored_rows
                    scores = []
                    for b in args.budgets:
                        assert [r["id"] for r in result["tier2"][b]["per_item"][arm]] == [wrong.id]
                        metrics = result["tier2"][b]["results"][arm]
                        scores.append(metrics["margin_gain"] - penalty * metrics["anchor_kl"])
                        if arm != "dwc":
                            ci = result["tier2"][b]["paired_ci95"][f"dwc_vs_{arm}"]["accuracy"]
                            assert ci == [result["tier2"][b]["results"]["dwc"]["accuracy"] - metrics["accuracy"]] * 3
                    assert scores[0] >= -1e-6 and scores[1] >= scores[0] - 1e-6
                assert len(result["tier1"]["per_item"]["dwc"][0]["scores"]) == len(METRICS)
            assert (len(calls), sum(calls)) == (expected_calls, expected_rows)


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    torch.default_generator.manual_seed(23)
    local = not args.download_assets
    mini = ModelRevision(*MODELS["minicpm5_1b"])
    with TemporaryDirectory(prefix="dwc-v21-transfer-") as tmp, ExitStack() as no_backward:
        for obj, name in ((torch.Tensor, "backward"), (torch.autograd, "backward"), (torch.autograd, "grad")):
            no_backward.enter_context(patch.object(obj, name, side_effect=AssertionError("Autograd was invoked")))
        temporary = Path(tmp)
        checkpoint = temporary / (args.checkpoint.name if args.checkpoint is not None else "policy.pt")
        if args.checkpoint is not None:
            # A running trainer can atomically replace best.pt between tests.
            checkpoint.write_bytes(args.checkpoint.read_bytes())
        else:
            theta = dwc.DecentralizedController.initialize(torch.Generator().manual_seed(42))
            save_checkpoint(checkpoint, dict(schema=SCHEMA, theta=theta, generation=0, ablation="none",
                                             settings={"controller": {"active_fraction": .25}, "data_sha256": "smoke"}))
        policy = read_checkpoint(checkpoint)
        print(f"{checkpoint.name}: schema {policy['schema']}, generation {policy['generation']}, "
              f"SHA-256 {file_digest(checkpoint)}", flush=True)
        source, config, _ = load_assets(mini, local_files_only=local)
        check_legacy_identity(tiny_model("minicpm5_1b", mini, source, config))
        for key, spec in TRANSFER_MODELS.items():
            source, config, tokenizer = load_assets(spec, local_files_only=local)
            totals, changes = check_tokenizer(tokenizer, config.get_text_config().vocab_size)
            model = tiny_model(key, spec, source, config)
            provider = UniversalContrastBasis(model)
            original = {name: value.clone() for name, value in model.state_dict().items()}
            for prompt_length in (1, 9):
                prompt = torch.arange(1, 1 + prompt_length)[None]
                _, _, observations = provider._observe(prompt)
                check_axes(provider, observations, provider.capture(prompt))
            # A Qwen prefill that crosses a 64-token recurrence chunk boundary.
            length = 66 if key == "qwen3_5_2b" else 9
            count, error = check_pullbacks(model, provider, torch.arange(1, length + 1)[None])
            check_prompt_and_hooks(model, provider, tokenizer)
            check_evaluation(key, model, tokenizer, checkpoint, temporary)
            assert_frozen(model, original)
            print(f"PASS {key}: {type(model).__name__}, {count} projections, max finite-difference error {error:.3g}, "
                  f"{totals}, {changes} tokenization boundary fallbacks, both evaluation tiers and verifiers", flush=True)
    print("DWC-v2.1 transfer CPU smoke passed with zero backward calls and bit-identical frozen weights.", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Train-time schema-3 checkpoint to evaluate unchanged")
    parser.add_argument("--download-assets", action="store_true", help="Fetch pinned configs, tokenizers and source files")
    args = parser.parse_args(argv)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error('Run the CPU smoke test with CUDA_VISIBLE_DEVICES=""')
    run(args)


if __name__ == "__main__":
    main()

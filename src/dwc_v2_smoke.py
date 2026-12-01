"""CPU acceptance tests for the controller, trainer, and paired evaluator."""

from collections import Counter
from contextlib import ExitStack, closing
import json
import math
from pathlib import Path
import random
from tempfile import mkdtemp
from unittest.mock import patch

import torch
from torch import nn

if __package__:
    from . import dwc_controller as v1
    from . import dwc_v2_controller as dwc
    from .dwc_v2_data import (BANKS, EXCLUDED, MODELS, OFFICIAL, TOKENIZER_SHA, BalancedBanks, DecisionExample,
                              benchmark_exclusions, load_banks, model_source, official_examples, words)
    from .dwc_v2_training import es_generation, load_training_data, read_checkpoint, train
    from .eval_dwc_v2 import (BaselineSettings, Evaluation, checkpoints, guided_run, legacy_rollout, native_legacy_basis,
                              parse_args as evaluation_args, pooled_results, tune_baselines)
else:
    import dwc_controller as v1
    import dwc_v2_controller as dwc
    from dwc_v2_data import (BANKS, EXCLUDED, MODELS, OFFICIAL, TOKENIZER_SHA, BalancedBanks, DecisionExample,
                             benchmark_exclusions, load_banks, model_source, official_examples, words)
    from dwc_v2_training import es_generation, load_training_data, read_checkpoint, train
    from eval_dwc_v2 import (BaselineSettings, Evaluation, checkpoints, guided_run, legacy_rollout, native_legacy_basis,
                             parse_args as evaluation_args, pooled_results, tune_baselines)


def model_variants(source):
    from transformers import AutoConfig, AutoModelForCausalLM, LlamaConfig

    common = dict(vocab_size=64, num_hidden_layers=2, hidden_size=24, num_attention_heads=4,
                  num_key_value_heads=4, intermediate_size=40, head_dim=6)
    yield "MHA", AutoModelForCausalLM.from_config(LlamaConfig(**common), attn_implementation="sdpa")
    for key in MODELS:
        snapshot = model_source(key, source if key == "minicpm5_1b" else None)
        config = AutoConfig.from_pretrained(snapshot, local_files_only=True)
        # Retain actual projection widths and attention grouping in a single randomly initialized layer.
        config.num_hidden_layers = 1
        config.vocab_size = 64
        config.pad_token_id, config.eos_token_id, config.bos_token_id = 0, 2, 1
        yield key, AutoModelForCausalLM.from_config(config, attn_implementation="sdpa", dtype=torch.float32)


def sample_example(qid="test", offset=0):
    prompt = (1, 3, 2, 4 + offset)
    return DecisionExample(qid, (prompt + (5, 6), prompt + (7, 8, 3), prompt + (9,)), 4, 0, "test")


def assert_frozen(model, original):
    def bytes_view(tensor):
        return tensor.detach().reshape(-1).contiguous().view(torch.uint8)

    assert all(torch.equal(bytes_view(value), bytes_view(original[key])) for key, value in model.state_dict().items())
    assert all(p.device.type == "cpu" and not p.requires_grad and p.grad is None for p in model.parameters())
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())


def test_prompt_axes():
    # These states give the coordinate frame before rotation, including the sign of the velocity axis.
    coordinates = torch.tensor([[0., 2., 1.], [0., 0., -1.], [3., 0., 0.]])
    helmert = torch.tensor([[1., 1., 1.], [1., -1., 0.], [1., 1., -2.]]) / torch.tensor([[3.], [2.], [6.]]).sqrt()
    torch.testing.assert_close(dwc.prompt_axes(coordinates), helmert, atol=1e-7, rtol=0.)
    tail = torch.randn(24, 32, generator=torch.Generator().manual_seed(17)).bfloat16()
    torch.testing.assert_close(dwc.prompt_axes(tail), dwc.prompt_axes(tail[-16:].float()), atol=0., rtol=0.)
    tiny = tail[-16:].float() * 1e-16
    torch.testing.assert_close(dwc.prompt_axes(tiny), dwc.prompt_axes(tail), atol=2e-6, rtol=0.)
    for x in (coordinates, tail.float(), tail[-2:].float(), tail[-1:].float(), tiny,
              tail[-1:].float().repeat(4, 1), torch.zeros(3, 32)):
        v_axis = dwc.prompt_axes(x)
        torch.testing.assert_close(v_axis.T @ v_axis, torch.eye(3), atol=2e-6, rtol=0.)
        assert torch.equal(v_axis, dwc.prompt_axes(x))
        if x[-1].any():
            assert torch.allclose(x[-1] @ v_axis, torch.full((3,), x[-1].norm() / math.sqrt(3)), atol=1e-4)
            assert (x[-1] @ v_axis > 0.).all()
    assert torch.linalg.matrix_rank(coordinates @ dwc.prompt_axes(coordinates)).item() == 3
    print("PASS Helmert input axes: equal positive decision-token projections, rank-three example, deterministic fallbacks")


def test_norm_pullback():
    x, z, v = torch.randn(12), torch.randn(12, 2), torch.randn(12)
    for norm in (nn.RMSNorm(12), nn.RMSNorm(12, eps=1e-6), nn.LayerNorm(12, eps=1e-6)):
        norm.weight.copy_(torch.randn_like(norm.weight))
        expected = v @ dwc.norm_pullback(norm, x, z)
        measured = ((norm(x + .001 * v) - norm(x - .001 * v)) @ z) / .002
        torch.testing.assert_close(expected, measured, atol=8e-4, rtol=8e-4)


def test_attention_pullback(model, prompt):
    layer, observed = model.model.layers[0], {}
    attention = layer.self_attn
    target = torch.randn(model.config.hidden_size, 2) * .03

    def save(key):
        def store(_, _args, output):
            observed[key] = output
        return store

    with ExitStack() as hooks:
        for role in ("q_proj", "k_proj", "v_proj"):
            hooks.callback(getattr(attention, role).register_forward_hook(save(role)).remove)
        hooks.callback(model.model.rotary_emb.register_forward_hook(save("position")).remove)
        model.model(input_ids=prompt, use_cache=False)
    q, k, v = (observed[role][0] for role in ("q_proj", "k_proj", "v_proj"))
    pulled = dwc.attention_pullbacks(attention, q[-1], k, v, observed["position"], target)
    eps = .05
    for role, analytic in zip(("q_proj", "k_proj", "v_proj"), pulled):
        observed.clear()
        direction = dwc.unit(torch.randn(analytic.shape[0]))

        def change(sign):
            def apply(_, _args, output):
                modified = output.clone()
                modified[0, -1] += eps * sign * direction
                return modified
            return apply

        with ExitStack() as edit:
            edit.callback(attention.o_proj.register_forward_hook(save("output")).remove)
            values = []
            for sign in (1., -1.):
                handle = getattr(attention, role).register_forward_hook(change(sign))
                try:
                    model.model(input_ids=prompt, use_cache=False)
                    values.append(observed["output"][0, -1])
                finally:
                    handle.remove()
        measured = ((values[0] - values[1]) @ target) / (2. * eps)
        torch.testing.assert_close(direction @ analytic, measured, atol=8e-6, rtol=.02)


def test_basis(model, label, theta):
    provider = dwc.PredictiveContrastBasis(model)
    original = {k: v.clone() for k, v in model.state_dict().items()}
    row = sample_example()
    alt = DecisionExample("permuted", (row.prompt + (11, 12, 13), row.prompt + (10,)), row.cut, 1)
    prompt = torch.tensor([row.prompt])
    visits = []
    decision_inputs = {}

    def observe(_, _args, kwargs):
        ids = kwargs["input_ids"]
        assert ids.device.type == "cpu" and not torch.is_grad_enabled() and not kwargs["use_cache"]
        visits.append(ids.clone())

    def observe_decision(module, args):
        decision_inputs[module] = args[0][0, -1].float().clone()

    handle = model.model.register_forward_pre_hook(observe, with_kwargs=True)
    try:
        state = torch.get_rng_state()
        with ExitStack() as record_inputs:
            for modules in provider.modules:
                for module in modules:
                    record_inputs.callback(module.register_forward_pre_hook(observe_decision).remove)
            capture = provider.capture(prompt)
        repeat = provider.capture(torch.tensor([alt.prompt]))
        assert torch.equal(torch.get_rng_state(), state)
        assert len(visits) == 2 and all(torch.equal(t, prompt) for t in visits)
        assert torch.equal(capture.features, repeat.features) and capture.features.abs().max() <= 1.
        weight_scales = (scale for scales in provider.weight_scale for scale in scales)
        for axis, again, weight_scale in zip(capture.axes, repeat.axes, weight_scales, strict=True):
            assert axis.module is again.module
            for a, b in ((axis.u, again.u), (axis.v, again.v), (axis.scale, again.scale)):
                assert torch.equal(a, b)
            torch.testing.assert_close(axis.u.T @ axis.u, torch.eye(3), rtol=0., atol=2e-5)
            torch.testing.assert_close(axis.v.T @ axis.v, torch.eye(3), rtol=0., atol=2e-5)
            x = decision_inputs[axis.module]
            projection = x @ axis.v
            torch.testing.assert_close(projection, torch.full((3,), x.norm() / math.sqrt(3)), atol=1e-4, rtol=0.)
            gain = dwc.linear_product(axis.module.weight, dwc.unit(x)[:, None])[:, 0]
            torch.testing.assert_close(axis.u[:, 0], dwc.unit(gain), atol=2e-6, rtol=0.)
            expected_norm = .14 * x.norm() * gain.norm().maximum((.1 * weight_scale).clamp_min(1e-5))
            update = (projection * axis.scale) @ axis.u.T
            torch.testing.assert_close(update.norm(), expected_norm, atol=2e-6, rtol=2e-5)
        one = provider.capture(prompt[:, :1])
        assert all(torch.isfinite(a.u).all() for a in one.axes)
        ctrl = dwc.DecentralizedController()
        pose = ctrl.reflex(capture.features, theta)
        assert torch.equal(pose, ctrl.reflex(repeat.features, theta))
        # An independent provider can supply the same sensor contract at another rank.
        torch.testing.assert_close(ctrl.reflex(capture.features[:, :2], theta), pose[:, :, :2])
        q, k, v, o = capture.axes[:4]
        heads = model.config.num_attention_heads
        kv_heads = model.config.num_key_value_heads
        width = model.model.layers[0].self_attn.head_dim
        assert q.u.shape[0] == o.v.shape[0] == heads * width
        assert k.u.shape[0] == v.u.shape[0] == kv_heads * width

        batch = dwc.DecisionBatch(model, row, ((1, 16, 4), (1, 17, 6, 5)), 0, pose_batch=1)
        base, anchors = batch.clean()
        with dwc.edit_basis(capture) as editor:
            zero = batch.measure(editor, torch.zeros_like(pose), anchors)
            assert torch.equal(zero.nll, base.nll) and torch.equal(zero.kl, base.kl)
            moved = batch.measure(editor, pose, anchors)
            assert torch.isfinite(moved.nll).all() and moved.kl.item() > 0.
        assert torch.equal(batch.clean()[0].nll, base.nll)
    finally:
        handle.remove()
    test_attention_pullback(model, prompt)
    assert_frozen(model, original)
    print(f"PASS {label}: heads={heads}/{kv_heads}, head_dim={width}, calibrated axes, prompt-only capture, frozen weights")
    return provider, original


def test_ablations_and_generation(model, provider, theta):
    prompt = torch.tensor([sample_example().prompt])
    full = provider.capture(prompt)
    gain = dwc.PredictiveContrastBasis(model, "gain-only").capture(prompt)
    sensors = dwc.PredictiveContrastBasis(model, "no-predictive-sensors").capture(prompt)
    for axis, only_gain, masked in zip(full.axes, gain.axes, sensors.axes, strict=True):
        assert torch.equal(only_gain.v, axis.v) and torch.equal(only_gain.scale, axis.scale)
        torch.testing.assert_close(only_gain.u, dwc.unit(dwc.linear_product(axis.module.weight, axis.v)))
        assert torch.equal(masked.u, axis.u)
    assert not sensors.features[:, :, [11, 12, 14, 15]].any()
    baseline = dwc.Score(torch.tensor([[2., 1.]]), torch.zeros(1))
    corrected = dwc.Score(torch.tensor([[.9, 1.2]]), torch.tensor([.1]))
    assert dwc.objective(corrected, baseline, 0).item() > dwc.objective(corrected, baseline, 0, "gold-nll").item()
    ctrl = dwc.DecentralizedController(ablation="dense-no-credit")
    noise = dwc.NoisePlan.draw(2, 1, full.features.shape[:2], torch.Generator().manual_seed(33))
    proposals = []

    def accept(pose):
        proposals.append(pose)
        return torch.ones(1) * len(proposals)

    ctrl.rollout(full.features, theta, noise, accept)
    assert ((proposals[1] != proposals[0]).any(2)).all()
    with dwc.edit_basis(full) as editor:
        editor.coefficients = ctrl.reflex(full.features, theta)
        generated = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                                   max_new_tokens=2, pad_token_id=0)
        assert torch.equal(generated[:, :prompt.shape[1]], prompt) and generated.shape[1] > prompt.shape[1]
    with patch.object(model.model, "forward", side_effect=RuntimeError("failed prompt")):
        try:
            provider.capture(prompt)
        except RuntimeError as err:
            assert str(err) == "failed prompt"
        else:
            raise AssertionError("Missing forward exception")
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())
    print("PASS all four ablations, label-free generation, and hook cleanup after a failed forward")


def test_search(model, provider, theta):
    row = sample_example()
    ctrl = dwc.DecentralizedController()
    trials, budgets = 3, (10, 20)
    rng = torch.Generator(device="cpu").manual_seed(24)
    batch = dwc.DecisionBatch(model, row, ((1, 16, 4), (1, 17, 6, 5)), 0, pose_batch=2)
    clean, anchor = batch.clean()
    prompt = torch.tensor([row.prompt])
    with closing(v1.IntrinsicBody(model)) as legacy:
        captured, basis = legacy.capture_with(lambda: provider.capture(prompt))
        old_theta = torch.randn(v1.NUM_PARAMS, generator=rng) * .1
        native = native_legacy_basis(legacy, captured, basis)
        native_pose = v1.reflex(captured, v1.unpack(old_theta))[0]
        with dwc.edit_basis(native) as editor:
            new_nll = batch.measure(editor, native_pose.reshape(1, -1, 3), anchor).nll
        direct = torch.cat([legacy.score(torch.tensor([seq]), row.cut, captured.directions, native_pose)
                            for seq in row.sequences])
        torch.testing.assert_close(new_nll[0], direct, rtol=1e-6, atol=1e-6)
        noise = dwc.NoisePlan.draw(20, trials, basis.features.shape[:2], rng)
        seen = []

        def observe(_, _args, kwargs):
            seen.append(kwargs["input_ids"].shape[0])

        handle = model.model.register_forward_pre_hook(observe, with_kwargs=True)
        try:
            with dwc.edit_basis(basis) as editor:
                for method in (
                    lambda f: ctrl.rollout(basis.features, theta.expand(trials, -1), noise, f),
                    lambda f: v1_result(f, captured, old_theta, noise),
                    lambda f: dwc.elitist_es(f, noise.perturbations, .35),
                    lambda f: dwc.two_point_spsa(f, noise.perturbations, .5, .2),
                ):
                    seen.clear()
                    result = guided_run(batch, clean, anchor, editor, noise, budgets, method)
                    assert len(seen) == 40 and sum(seen) == 60 * batch.rows
                    b0, b10, b20 = clean.margin(row.gold), result[10].margin(row.gold), result[20].margin(row.gold)
                    assert (b0 <= b10).all() and (b10 <= b20).all()
        finally:
            handle.remove()
    proposals = []

    def score(x):
        proposals.append(x.clone())
        return -(x - .12).square().mean((1, 2)) + .0144

    out = ctrl.rollout(basis.features, theta.expand(trials, -1), noise, score)
    incumbent = torch.zeros_like(out.best_pose)
    best = torch.zeros_like(out.best_score)
    for i, proposal in enumerate(proposals):
        if i:
            assert ((proposal != incumbent).any(2).sum(1) <= round(ctrl.active_fraction * len(basis.axes))).all()
        observed = -(proposal - .12).square().mean((1, 2)) + .0144
        incumbent = torch.where((observed > best)[:, None, None], proposal, incumbent)
        best = torch.maximum(best, observed)
    assert torch.equal(out.best_pose, incumbent)
    try:
        dwc.two_point_spsa(lambda _: (_ for _ in ()).throw(AssertionError("Unexpected query")),
                           noise.perturbations[:9], .5, .2)
    except ValueError:
        pass
    else:
        raise AssertionError("SPSA accepted an odd budget")
    print("PASS four search methods: B=10/20, 60 scored poses and 40 backbone calls at B=20 (3 trials, pose batch=2)")


def v1_result(oracle, captured, theta, noise):
    return legacy_rollout(oracle, captured, theta, "none", noise.perturbations)


def test_sparse_gating(theta):
    controller = dwc.DecentralizedController()
    rng = torch.Generator().manual_seed(813)
    for modules, expected in ((1, 1), (168, 42), (196, 49), (252, 63)):
        features = torch.zeros(modules, dwc.RANK, dwc.FEATURES)
        noise = dwc.NoisePlan.draw(2, 2, features.shape[:2], rng)
        proposals = []

        def observe(pose):
            proposals.append(pose)
            return pose.new_zeros(len(pose))

        controller.rollout(features, theta.expand(2, -1), noise, observe)
        assert not proposals[0].any()
        assert (proposals[1].ne(0.).any(2).sum(1) == expected).all()
    print("PASS sparse rollout: 42/168, 49/196, and 63/252 perturbed modules, with a minimum of one")


def test_first_es_gradient(model, provider, initial):
    args = dwc.parse_args([])
    assert (args.generations, args.pop_pairs, args.problems_per_gen, args.eval_every) == (120, 12, 5, 10)
    assert args.pose_batch == 12
    controller = dwc.DecentralizedController()
    theta = initial.clone()
    optimizer = torch.optim.Adam([theta], lr=args.lr, weight_decay=args.weight_decay)
    rows = tuple(sample_example(f"first-es-{i}", i) for i in range(args.problems_per_gen))
    anchors = ((1, 16, 4), (1, 17, 6, 5))
    rng = torch.Generator().manual_seed(42)
    gradients, forwards = [], Counter()

    def record_gradient(_optimizer, _args, _kwargs):
        gradients.append(theta.grad.clone())

    def record_forward(_model, _args, kwargs):
        forwards[kwargs["input_ids"].shape[0]] += 1

    with ExitStack() as hooks:
        hooks.callback(optimizer.register_step_pre_hook(record_gradient).remove)
        hooks.callback(model.model.register_forward_pre_hook(record_forward, with_kwargs=True).remove)
        es_generation(model, provider, controller, theta, optimizer, rng, args, rows, anchors, 0)
    gradient, = gradients
    assert torch.isfinite(gradient).all()
    weight_gradients = controller.unpack(gradient)[::2]
    assert all(g.norm() > 0. for g in weight_gradients)
    input_rows = len(rows[0].sequences) + len(anchors)
    assert forwards == {1: len(rows), input_rows: len(rows), 12 * input_rows: len(rows) * args.steps * 2}
    print(f"PASS first-generation antithetic ES: estimate norm={gradient.norm().item():.6g} before Adam, "
          "all three weight matrices reached, 24 poses in two decoder calls per rollout step")


def same_state(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same_state(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same_state(x, y) for x, y in zip(a, b))
    return a == b


def test_resume(model, provider):
    work = Path(mkdtemp(prefix="dwc-v2-cpu-"))
    pools = {split: {"test": tuple(sample_example(f"{split}-{i}", i) for i in indices)}
             for split, indices in (("train", range(4)), ("holdout", (4,)), ("tune", (5,)))}
    banks = BalancedBanks(pools, "synthetic-fixture", {})
    common = ["--pop-pairs", "2", "--steps", "3", "--problems-per-gen", "2", "--eval-every", "2",
              "--pose-batch", "3", "--active-fraction", "0.15"]
    anchors = ((1, 16, 4), (1, 17, 6, 5))

    def run(output, generations, *extra):
        args = dwc.parse_args([*common, "--out-dir", str(output), "--generations", str(generations), *extra])
        return train(model, provider, banks, args, anchors, 0, {"model": "CPU smoke fixture"})

    random.seed(838)
    torch.default_generator.manual_seed(753)
    initial = dwc.DecentralizedController.initialize(torch.Generator().manual_seed(42))
    first = run(work / "split", 2)
    assert first["generation"] == 2 and not torch.equal(initial, first["theta"])
    random.seed(999)
    torch.default_generator.manual_seed(999)
    resumed = run(work / "split", 3, "--resume", str(work / "split/final.pt"))
    random.seed(838)
    torch.default_generator.manual_seed(753)
    direct = run(work / "direct", 3)
    assert resumed["generation"] == 3 and not torch.equal(first["theta"], resumed["theta"])
    assert same_state(resumed, direct)
    for name in ("best.pt", "final.pt"):
        assert same_state(read_checkpoint(work / "split" / name), read_checkpoint(work / "direct" / name))
    eval_args = evaluation_args(["--cpu-smoke-test", "--checkpoint", f"current={work / 'direct/final.pt'}"])
    policies, _, _ = checkpoints(eval_args, torch.device("cpu"))
    controller, params = policies["current"]
    assert controller.active_fraction == .15 and torch.equal(params, direct["theta"])
    print("PASS antithetic ES: bitwise resume through generation 3 and evaluation checkpoint loading")


def test_evaluation(model, theta):
    class Tokenizer:
        pad_token_id = 0

        @staticmethod
        def encode(text, add_special_tokens=True):
            return [1, 2, 3, len(text) % 19 + 4]

    args = evaluation_args(["--cpu-smoke-test", "--budgets", "2", "4", "--trials", "2"])
    assert (args.train_per_bank, args.holdout_per_bank, args.tune_per_bank, args.max_length, args.pose_batch) == (256, 6, 4, 256, 12)
    controller = dwc.DecentralizedController()
    rng = torch.Generator().manual_seed(6)
    old = torch.randn(v1.NUM_PARAMS, generator=rng) * .1
    legacy = {"v1": (old, "none")}
    current = {"v2": (controller, theta)}
    rows = [(sample_example(qid, i), False) for i, qid in enumerate(("a", "b"))]
    with closing(Evaluation(model, Tokenizer(), current, legacy, BaselineSettings(), args)) as evaluator:
        output = evaluator.evaluate("swag20", rows, tier1=True, guided_items=2)
    pooled = pooled_results({"example": output}, current, legacy, args.budgets)
    assert output["tier1"]["items"] == pooled["tier1_micro"]["items"] == 2
    assert output["prompt_forwards"] == output["clean_forwards"] == 2 and output["b0_forwards"] == 4
    assert all(out["items"] == 2 for out in pooled["tier2_official"].values())
    assert "v2_vs_v1" in output["tier2"][4]["paired_ci95"]
    grid = tune_baselines(model, [row for row, _ in rows], ((1, 5, 7), (1, 8, 9)), 0, args)
    assert grid["items"] == 2 and len(grid["grid_scores"]) == 8 and grid["budgets"] == [2, 4]
    print("PASS unified evaluator: shared prompt pass, native legacy B=0, matched subspace B>0, paired CIs, and tuning")


def test_banks(args):
    from transformers import AutoTokenizer

    source, tokenizer, banks = load_training_data(args)
    assert banks.audit["tokenizer_sha256"] == TOKENIZER_SHA
    assert banks.audit["protected_prompts"] >= 2672
    assert all(EXCLUDED.search(s) for s in ("arc/test/8", "OpenBookQA/train", "x/hellaswag_val/7", "x/swag/train"))
    exclusions = benchmark_exclusions()
    seen_ids, seen_prompts = set(), set()
    sizes = {"train": args.train_per_bank, "holdout": args.holdout_per_bank, "tune": args.tune_per_bank}
    for split, groups in banks.pools.items():
        assert set(groups) == BANKS.keys()
        for bank, rows in groups.items():
            assert len(rows) == sizes[split]
            for row in rows:
                text = tokenizer.decode(row.prompt, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                ids = row.sequences[0][:row.cut]
                full = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                assert row.id not in seen_ids and not EXCLUDED.search(row.id)
                assert not exclusions.matches(full) and not exclusions.matches(text)
                assert row.id.startswith(BANKS[bank][2])
                assert words(text) not in seen_prompts
                if BANKS[bank][0] in ("cot_contrast", "mc_letter", "binary", "mc_label"):
                    assert text.endswith("\nAnswer:") and row.basis_prompt is not None
                seen_ids.add(row.id)
                seen_prompts.add(words(text))
    defaults = dwc.parse_args([])
    draw_count = defaults.generations * defaults.problems_per_gen
    counts = Counter(row.bank for row in banks.rows("train", draw_count, defaults.order_seed))
    assert counts == dict.fromkeys(BANKS, 60)
    assert len(banks.rows("holdout")) == args.holdout_per_bank * len(BANKS)
    assert len(banks.rows("tune")) == args.tune_per_bank * len(BANKS)
    assert not ({r.id for r in banks.rows("tune")} & {r.id for r in banks.rows("holdout")})
    for key in MODELS:
        path = model_source(key, source if key == "minicpm5_1b" else None)
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        for benchmark, (count, _) in OFFICIAL.items():
            official = list(official_examples(tok, benchmark))
            assert len(official) == count
            if key == "minicpm5_1b":
                assert sum(changed for _, changed in official) == 0
    try:
        load_banks(args.bank_dir, model_source("qwen25_1_5b"), tokenizer, exclusions, train=1, holdout=1, tune=1)
    except ValueError as ex:
        assert "tokenizer SHA-256" in str(ex)
    else:
        raise AssertionError("Accepted an incompatible tokenizer")
    print(f"PASS real banks: at least {sum(sizes.values())} eligible rows in each of {len(BANKS)} banks, "
          f"{len(seen_ids)} unique IDs/prompts, zero split overlap, {draw_count} balanced draws, "
          f"{banks.audit['protected_prompts']} exclusion prompts, 2,672 pinned items × 3 tokenizers")
    print(json.dumps(banks.report(draw_count, defaults.order_seed), allow_nan=False))
    return source


@torch.no_grad()
def cpu_smoke_test(args):
    torch.set_num_threads(1)
    torch.default_generator.manual_seed(21)
    theta = dwc.DecentralizedController.initialize(torch.Generator().manual_seed(42))
    assert theta.numel() == 757
    weights = dwc.DecentralizedController.unpack(theta)
    assert all(w.any() for w in weights[::2]) and not any(b.any() for b in weights[1::2])
    source = test_banks(args)
    with ExitStack() as prohibit_backward:
        for obj, name in ((torch.Tensor, "backward"), (torch.autograd, "backward"), (torch.autograd, "grad")):
            prohibit_backward.enter_context(patch.object(obj, name, side_effect=AssertionError("Autograd was invoked")))
        test_prompt_axes()
        test_norm_pullback()
        test_sparse_gating(theta)
        for label, model in model_variants(source):
            provider, original = test_basis(model, label, theta)
            if label == "MHA":
                test_search(model, provider, theta)
                test_first_es_gradient(model, provider, theta)
                test_resume(model, provider)
                test_evaluation(model, theta)
                test_ablations_and_generation(model, provider, theta)
                assert_frozen(model, original)
    print("DWC-v2 CPU smoke test PASSED (zero backward calls and unchanged model state).", flush=True)

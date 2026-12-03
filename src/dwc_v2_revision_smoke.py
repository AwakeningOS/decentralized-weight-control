"""CPU acceptance tests for the DWC-v2.1 major revision experiments."""

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from textwrap import dedent
from types import SimpleNamespace
from unittest.mock import patch

import torch

from . import eval_dwc_v2_mbpp as mbpp
from . import eval_dwc_v2_revision as revision
from .dwc_v2_architectures import UniversalContrastBasis
from .dwc_v2_controller import ANCHORS, FEATURES, RANK, DecisionBatch, NoisePlan, PredictiveContrastBasis, edit_basis
from .dwc_v2_data import OFFICIAL, ROOT, DecisionExample, file_digest, words
from .dwc_v2_smoke import assert_frozen
from .export_bank_audit import DATA_SHA256, DEFAULT_OUTPUT, export_archive, verify_archive


class FixtureTokenizer:
    pad_token_id = 0

    def encode(self, text, add_special_tokens=True):
        tokens = re.findall(r"\w+|[^\w\s]", text)
        prefix = [1] if add_special_tokens else []
        return prefix + [2 + sum(map(ord, token)) % 62 for token in tokens]


class CodeTokenizer(FixtureTokenizer):
    def __init__(self, completions):
        self.completions = iter(completions)

    def batch_decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert skip_special_tokens and not clean_up_tokenization_spaces
        codes = next(self.completions)
        assert len(ids) == len(codes)
        return codes


def fixture_models():
    from transformers import AutoModelForCausalLM, GraniteConfig, LlamaConfig

    settings = {
        "vocab_size": 64, "hidden_size": 24, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "intermediate_size": 40, "bos_token_id": 1, "pad_token_id": 0,
        "eos_token_id": None, "max_position_embeddings": 512,
    }
    source = AutoModelForCausalLM.from_config(LlamaConfig(**settings), attn_implementation="sdpa")
    transfer = AutoModelForCausalLM.from_config(GraniteConfig(**settings, logits_scaling=2.), attn_implementation="sdpa")
    return source.eval().requires_grad_(False), transfer.eval().requires_grad_(False)


def fixture_row(qid, bank="fixture"):
    prefix = (1, 2, 3, 4, 5, 6, 7, 8, 9)
    return DecisionExample(qid, (prefix + (10,), prefix + (11, 12), prefix + (13,)), len(prefix), 0, bank)


def check_fixed_and_guided(controller, theta):
    features = torch.randn(2, 7, RANK, FEATURES)
    dynamic = torch.randn(2, 7, RANK, controller.DYNAMIC)
    values = theta.new_tensor((-.4, .2, .075, .9, -1.))
    scalar = revision.fixed_scalar_theta(values, theta)
    unpacked = controller.unpack(scalar.expand(2, -1))
    for static, state in ((features, dynamic), (100 * features - 2., -5 * dynamic + 1.)):
        output = torch.stack(controller._policy(static, state, unpacked), dim=-1)
        assert torch.equal(output, values.expand_as(output))
    assert all(not weight.any() for weight in unpacked[::2])

    e = torch.eye(6)
    history = torch.stack((e[0], -2. * e[0], 3. * e[1], torch.zeros(6)), dim=1)
    axes = revision.history_axes(history)
    assert axes.shape == (6, 2) and torch.allclose(axes.T @ axes, torch.eye(2))
    transform = torch.stack([revision.guided_direction(eps, axes) for eps in e], dim=1)
    expected = .5 * e + .5 * (6 / 2) * axes @ axes.T
    assert torch.allclose(transform @ transform.T, expected)
    assert torch.equal(revision.guided_direction(e[0], axes[:, :0]), e[0])

    noise = NoisePlan(torch.ones((2, 1, 4, RANK)),
                      torch.tensor([[[1., 0., 0., 0.]], [[0., .2, 0., 0.]]]))
    proposals = []

    def feedback(pose):
        proposals.append(pose)
        return pose.new_tensor([1. if len(proposals) == 1 else 0.])

    best, score = revision.sparse_es(feedback, noise, .5, .75)
    assert torch.equal(best, proposals[0]) and score.item() == 1.
    assert proposals[0][0, 0].eq(.5).all() and not proposals[0][0, 1:].any()
    assert torch.allclose(proposals[1][0, 0], best[0, 0] + .5 + .75 * .2 * best[0, 0] * math.tanh(5.))
    assert not proposals[1][0, 1:].any()
    print("PASS constant raw outputs, rank-deficient guided covariance, sparse credit and rollback", flush=True)


def check_cohorts(model, tokenizer):
    first = fixture_row("template")
    tied = (first.sequences[0], first.sequences[0])
    rows = {
        name: [(replace(first, id=f"{name}-{i}", bank=name, gold=int(i % 7 != 0), sequences=tied), False)
               for i in range(145)]
        for name in OFFICIAL
    }
    anchors = revision.tokenize_anchors(tokenizer, ANCHORS)
    evaluation, tuning, forwards = revision.select_cohorts(model, rows, anchors, 0, 4, 100, 20)
    for name, inputs in rows.items():
        errors = [row.id for row, _ in inputs if row.gold]
        assert [row.id for row in evaluation[name]] == errors[:100]
        assert [row.id for row in tuning[name]] == errors[100:120]
        assert forwards[name] == next(i for i, (row, _) in enumerate(inputs, 1) if row.id == errors[119])
    assert len(revision.item_ids(evaluation)) == 300 and len(revision.item_ids(tuning)) == 60
    assert revision.item_ids(evaluation).isdisjoint(revision.item_ids(tuning))
    print("PASS pinned-order cohort selection at clean-error ordinals 1–100 and 101–120", flush=True)


def check_revision(model, tokenizer, controller, theta):
    provider = UniversalContrastBasis(model)
    decoder = provider.decoder
    args = SimpleNamespace(layer_counts=(1, 2), budgets=(10, 20), trials=4, pose_batch=3,
                           unseen_pose_batch=2, kl_penalty=.5, seed=2026)
    suite = revision.RevisionEvaluation(decoder, provider, tokenizer, controller, theta, args)
    row = fixture_row("test-a")
    batch, clean, anchor, basis, noise = suite.prepare(row)
    small_basis, small_noise = revision.restrict_search(basis, noise, suite.layer_groups[1][1])
    assert small_basis.features.shape == (7, RANK, FEATURES)
    assert torch.equal(small_basis.features, basis.features[7:])
    assert small_basis.features[..., 7].eq(1.).all()
    assert torch.equal(small_noise.perturbations, noise.perturbations[:, :, 7:])
    assert torch.equal(small_noise.gates, noise.gates[:, :, 7:])
    assert revision.evenly_spaced_layers(40, 1) == (20,)
    assert revision.evenly_spaced_layers(40, 5) == (0, 10, 20, 29, 39)
    for count in (5, 10, 20, 30, 40):
        layers = revision.evenly_spaced_layers(40, count)
        assert len(layers) == count and tuple(sorted(set(layers))) == layers
    assert revision.evenly_spaced_layers(40, 40) == tuple(range(40))

    assert len(revision.UNSEEN_ANCHOR_DOMAINS) == 5
    assert all(len(group) == 4 for group in revision.UNSEEN_ANCHOR_DOMAINS.values())
    assert not {words(s) for s in ANCHORS}.intersection(map(words, revision.UNSEEN_ANCHORS))
    probe = revision.unseen_probe(decoder, tokenizer, 0, pose_batch=2)
    assert probe.positions == 160 and probe.forwards == 1
    with edit_basis(basis) as editor:
        _, trace = revision.decision_rollout(batch, clean, anchor, editor, noise, args.budgets,
                                             suite.policy_run(basis, noise, theta), args.kl_penalty)
        before = (batch.forwards, batch.forward_rows)
        poses = torch.stack((torch.zeros_like(trace.best[0]), torch.full_like(trace.best[0], 1.)))
        kl = probe.measure(editor, poses)
        assert torch.isfinite(kl).all() and kl[0] == 0. and kl[1] > 0.
        assert (batch.forwards, batch.forward_rows) == before and probe.forwards == 2
        assert editor.coefficients is None

    # Exercise the complete source lattice and target aliases on a small tuning cohort.
    tune_args = SimpleNamespace(**{**vars(args), "budgets": (2, 4), "trials": 1})
    tuner = revision.RevisionEvaluation(decoder, provider, tokenizer, controller, theta, tune_args)
    calibration_row = fixture_row("tune-a")
    source = tuner.tune([calibration_row], 2, revision.GRIDS)
    assert source["item_ids"] == ["tune-a"] and source["dof"] == 42
    assert {arm: len(grid) for arm, grid in source["grid_scores"].items()} == {
        "elitist_es": 7, "two_point_spsa": 9, "sparse_es": 4, "sparse_es_credit": 16, "guided_es": 5,
    }
    _, _, _, tuning_basis, _ = tuner.prepare(calibration_row)
    expected = revision.zero_state_outputs(tuning_basis.features, theta).reshape(-1, 5).mean(0)
    torch.testing.assert_close(torch.tensor(source["fixed_scalar_outputs"]), expected, rtol=0, atol=0)
    calibration = tuner.tune([fixture_row("tune-target")], 1, tuple(revision.TARGET_METHODS.values()),
                             fixed_outputs=source["fixed_scalar_outputs"])
    assert calibration["dof"] == 21 and calibration["item_ids"] == ["tune-target"]

    second = fixture_row("test-b")
    second = replace(second, sequences=second.sequences[:2])
    cohorts = {"fixture-a": [row], "fixture-b": [second]}
    results, ledger = suite.evaluate(cohorts, source, {1: calibration})
    assert results[1]["dof"] == 21 and results[2]["dof"] == 42
    assert ledger["clean_forwards"] == 1 and ledger["positions"] == 160
    assert math.isclose(results[1]["norm_matched_radius"] * math.sqrt(21), calibration["dwc_mean_step_l2"])
    assert math.isclose(results[2]["norm_matched_radius"] * math.sqrt(42), source["dwc_mean_step_l2"])
    arms = {"dwc_v2_1", "untrained_dwc", "fixed_scalar_dwc", "norm_matched_es",
            "sparse_es", "sparse_es_credit", "guided_es", "elitist_es", "two_point_spsa"}
    for count, report in results.items():
        expected_arms = arms | (set(revision.TARGET_METHODS) if count == 1 else set())
        for name, outputs in report["benchmarks"].items():
            scored_row, = cohorts[name]
            for budget, result in outputs.items():
                assert set(result["results"]) == expected_arms
                assert result["queries_per_arm"] == {
                    "queries_per_trial": budget, "scored_poses": budget * 4, "backbone_forwards": budget * 2,
                    "backbone_rows": budget * 4 * (len(scored_row.sequences) + len(ANCHORS)),
                }
                for method, (record,) in result["per_item"].items():
                    assert record["id"] == scored_row.id
                    assert all(math.isfinite(record[key]) for key in revision.REVISION_METRICS)
                    assert record["anchor_kl"] >= 0. and record["unseen_anchor_kl"] >= 0.
                    assert record["mean_step_l2"] > 0. and record["best_pose_l2"] >= 0.
                    if method in ("sparse_es", "sparse_es_credit", "target_tuned_sparse_es_credit", "fixed_scalar_dwc"):
                        assert 0. < record["mean_active_modules"] <= round(.25 * count * 7)
                assert all("unseen_anchor_kl" in metrics for metrics in result["paired_ci95"].values())
        for budget in args.budgets:
            assert report["pooled"][budget]["items"] == 2
            assert len(report["pooled"][budget]["paired_ci95"]) == len(expected_arms) - 1
    print("PASS 21/42 DoF, native depths, nine matched-query arms, target arms and independent sequence KL", flush=True)


def check_sandbox():
    test = "assert increment(1) == 2"
    good = "def increment(x): return x + 1"
    for code, reward in (
        ("", 0.), ("def increment(x) return x", 0.), ("def another(x): return x", 0.),
        ("def increment(x): return missing", .25), ("def increment(x): return x", .50), (good, 1.),
        ("def increment(x): return math.ceil(x + .5)", 1.),
        ("from statistics import median\nimport heapq, string\ndef increment(x): return median([x, x + 2])", 1.),
        ("def increment(x):\n    import time\n    time.sleep(10)", .25),
        ("def increment(x):\n    return len(bytearray(1024**3))", .25),
        ("def increment(x):\n    import socket\n    socket.socket()", .25),
    ):
        assert mbpp.public_reward(code, test, ("import math",)) == reward, code
    with TemporaryDirectory(prefix="dwc-mbpp-fixture-") as directory:
        source = Path(__file__).resolve()
        assert mbpp.public_reward(f"def increment(x):\n    return len(open({str(source)!r}).read())",
                                  test, ()) == .25
        output = Path(directory) / "write_fixture.txt"
        assert mbpp.public_reward(f"def increment(x):\n    open({str(output)!r}, 'w').write('fixture')",
                                  test, ()) == .25
        assert not output.exists()
    fenced = "```python\nimport math\n\ndef helper(x):\n    return math.ceil(x)\n\ndef increment(x):\n    return helper(x + .5)\n\n"
    assert mbpp.public_reward(mbpp.extract_code(fenced + "print(increment(1))\n```\nExplanation."), test, ()) == 1.
    assert "print(" not in mbpp.extract_code(fenced + "print(increment(1))\n```")
    assert mbpp.extract_code(good + "\n\nThis function increments the argument.").strip() == good
    assert mbpp.extract_code(good + "\n\nassert increment(1) == 2") == good

    def rejected(code, public=test, held_out=()):
        assert mbpp.public_reward(code, public, ()) < 1., code
        assert mbpp.execute_candidate(code, (), held_out or (public,)) != "pass", code

    for module, function in (("sys", "exit"), ("os", "_exit")):
        for status in (0, 200):
            exit_call = f"{module}.{function}({status})"
            rejected(f"import {module}\ndef increment(x): {exit_call}")
            rejected(f"import {module}\n{exit_call}\n{good}")
    for definition, value in (("class AlwaysEqual:", "AlwaysEqual()"), ("class SubInt(int):", "SubInt(2)")):
        code = f"{definition}\n    def __eq__(self, other): return True\ndef increment(x): return {value}"
        rejected(code)
        assert mbpp.grade_public(code, test, ()).reason == "TypeError"
    modified_builtins = "import builtins\nbuiltins.AssertionError = KeyError\ndef increment(x): return x"
    rejected(modified_builtins)
    assert mbpp.execute_candidate(modified_builtins, (), (test,)) == "assertion"

    held_out = ("assert increment(8) == 9", "assert increment(-4) == -3")
    for values in ((2,), (9, -3)):
        forged = json.dumps({"status": "ok", "outputs": [mbpp.encode_value(value) for value in values]}).encode()
        rejected(dedent(f"""\
            import os
            def increment(x):
                for fd in range(3, 32):
                    try:
                        os.write(fd, {forged!r})
                    except OSError:
                        continue
                os._exit(0)
            """), held_out=held_out)

    frame_probe = dedent("""\
        import sys

        def inspect_environment():
            frame = sys._getframe()
            pending = []
            while frame is not None:
                if frame.f_globals.get('__name__') != '__candidate__':
                    pending.extend(frame.f_locals.values())
                    pending.extend(frame.f_globals.values())
                frame = frame.f_back
            seen = set()
            while pending:
                value = pending.pop()
                if id(value) in seen:
                    continue
                seen.add(id(value))
                if type(value) is str:
                    if value.lstrip().startswith('ass' + 'ert ') or 'mbpp_private' + '_sentinel_' in value:
                        return True
                elif type(value) is dict:
                    pending.extend(value.values())
                elif type(value) is list or type(value) is tuple:
                    pending.extend(value)
            return False

        def increment(x):
            exposed = inspect_environment()
            if x is None:
                return exposed
            return 'mbpp_private' + '_sentinel_' + str(x) if exposed else ''
        """)
    assert mbpp.execute_candidate(frame_probe, (), ("assert increment(None) is False",)) == "pass"
    private_tests = tuple(f"assert increment({x}) == 'mbpp_private_sentinel_{x}'" for x in (1, 8, -4))
    rejected(frame_probe, public=private_tests[0], held_out=private_tests[1:])

    for value in (None, True, -(1 << 20000), -0., float("inf"), float("-inf"), complex(2., -3.), "λ", b"\xff",
                  [1, "x"], (1, "x"), {1, "x"}, frozenset({1, "x"}), {(1,): (None,)}, Counter({"x": 2})):
        decoded = mbpp.decode_value(mbpp.encode_value(value))
        assert type(decoded) is type(value) and decoded == value
    assert math.isnan(mbpp.decode_value(mbpp.encode_value(float("nan"))))
    assert mbpp.execute_candidate("def increment(x): return 1 << 32768", (), (test,)) == "runtime"
    assert mbpp.execute_candidate("def increment(*args, **kwargs): return (args, kwargs)",
                                  ("from collections import Counter",),
                                  ("assert increment(*[1, 2], **{'a': Counter('aab')}) == "
                                   "((1, 2), {'a': Counter('aab')})",)) == "pass"
    counter = "draws = iter(range(3))\ndef increment(x): return x + next(draws)"
    ordered = ("assert increment(1) + increment(1) == 3", "assert increment(1) == 3")
    assert mbpp.execute_candidate(counter, (), ordered) == "pass"
    for invalid in ("increment(1)", f"{test}\n{test}", "assert increment(increment(1)) == 3"):
        assert mbpp.execute_candidate(good, (), (invalid,)) == "runtime"
    large = "def increment(x): return 'a' * x"
    assert mbpp.execute_candidate(large, (), ("assert increment(131072) == 'a' * 131072",)) == "pass"
    assert mbpp.execute_candidate(large, (), ("assert increment(1048576) == 'a' * 1048576",)) == "runtime"
    regex = r"def increment(x): return '\w'"
    assert mbpp.public_reward(mbpp.extract_code(regex), r"assert increment(1) == r'\w'", ()) == 1.
    warning = "import warnings\ndef increment(x):\n    warnings.warn('fixture', SyntaxWarning)\n    return x + 1"
    assert mbpp.grade_public(warning, test, ()).reason == "SyntaxWarning"
    print("PASS MBPP parent grading, typed values, sandbox restrictions and adversarial regressions", flush=True)


def check_cache(model, decoder, provider, tokenizer, controller, theta, args):
    suite = mbpp.MBPPEvaluation(model, decoder, provider, tokenizer, controller, theta, revision.BaselineSettings(), args)
    ids = torch.tensor([[1, 15, 3, 22, 14, 36, 7, 19]])
    basis = provider.capture(ids)
    pose = torch.linspace(-1., 1., len(basis.axes) * RANK).reshape(1, len(basis.axes), RANK)
    with edit_basis(basis) as editor:
        editor.coefficients = pose
        cached = suite.generate_tokens(ids)
        uncached = suite.generate_tokens(ids, use_cache=False)
    assert cached.shape[1] == ids.shape[1] + args.max_new_tokens
    assert torch.equal(cached, uncached)


def check_mbpp(model, tokenizer, controller, theta):
    provider = PredictiveContrastBasis(model)
    args = SimpleNamespace(budget=10, max_new_tokens=8, kl_penalty=.05, force_search_all=False, seed=2026)
    check_cache(model, model, provider, tokenizer, controller, theta, args)
    good, wrong, public_only = ("def increment(x): return x + 1", "def increment(x): return x",
                                "def increment(x): return 2")
    public, hidden = "assert increment(1) == 2", ("assert increment(8) == 9", "assert increment(-4) == -3")
    searched = {"clean_greedy": [], "best_of_b_sampling": [wrong, public_only, good, *([""] * 7)]}
    searched.update((arm, [first, *([""] * 9)]) for arm, first in zip(mbpp.METHODS[2:], (good, public_only, good), strict=True))
    completions = [[good], [wrong], searched["best_of_b_sampling"]]
    for arm in mbpp.METHODS[2:]:
        completions.extend([code] for code in searched[arm])
    suite = mbpp.MBPPEvaluation(model, model, provider, CodeTokenizer(completions), controller, theta,
                                revision.BaselineSettings(), args)
    items = [mbpp.MBPPItem(mbpp.PublicTask(i, "Write the successor function.", (), public), hidden) for i in (1, 2)]
    assert not hasattr(items[0].public, "hidden_tests") and not hasattr(items[0].public, "code")
    assert all(test not in mbpp.function_prompt(items[0].public) for test in hidden)
    search = True
    cases = []
    execute, grade = mbpp.execute_candidate_detailed, mbpp.grade_selected

    def checked_execute(code, imports, tests, *, target=None):
        if search:
            assert tests == (public,) and imports == ()
            cases.append(tests)
        return execute(code, imports, tests, target=target)

    def checked_grade(candidate, item):
        nonlocal search
        assert len(cases) == 8
        search = False
        return grade(candidate, item)

    with patch.object(mbpp, "execute_candidate_detailed", checked_execute), patch.object(mbpp, "grade_selected", checked_grade):
        report = json.loads(json.dumps(mbpp.evaluate(items, suite), allow_nan=False))
    assert report["all_items"]["items"] == 2 and report["public_fail_cohort"]["items"] == 1
    passed, failed = report["per_item"]
    counts = {good: (1, 2, 3), wrong: (0, 0, 0), public_only: (1, 0, 1)}
    public_results = {good: (1., "pass"), wrong: (.50, "assertion"), public_only: (1., "pass"), "": (0., "empty")}
    trace_fields = {"step", "code", "code_sha256", "public_reward", "public_verdict", "public_reason"}
    for row in (passed, failed):
        for arm, record in row["methods"].items():
            code = record["code"]
            assert record["code_sha256"] == mbpp.digest(code.encode())
            assert record["public_reward"] == public_results[code][0]
            for scope, success, total in zip(("public", "hidden", "full"), counts[code], (1, 2, 3), strict=True):
                assert record[f"{scope}_pass_rate"] is (success == total)
                execution = record[f"{scope}_exec"]
                assert execution == {
                    "verdict": "pass" if success == total else "assertion", "passed_tests": success,
                    "total_tests": total, "reason": execution["reason"],
                }
                assert type(execution["reason"]) is str and bool(execution["reason"]) is (success != total)
            trace = record["search_trace"]
            expected = [] if row is passed else searched[arm]
            assert [step["code"] for step in trace] == expected
            assert record["extra_generations"] == len(expected)
            for index, step in enumerate(trace, 1):
                weight_search = arm in mbpp.METHODS[2:]
                assert step.keys() == trace_fields | ({"anchor_kl", "objective"} if weight_search else set())
                assert step["step"] == index and step["code_sha256"] == mbpp.digest(step["code"].encode())
                assert (step["public_reward"], step["public_verdict"]) == public_results[step["code"]]
                assert type(step["public_reason"]) is str and bool(step["public_reason"]) is (step["public_verdict"] != "pass")
                if weight_search:
                    assert step["anchor_kl"] >= 0.
                    assert step["objective"] == step["public_reward"] - args.kl_penalty * step["anchor_kl"]
    assert all(record["code"] == good for record in passed["methods"].values())
    assert failed["methods"]["clean_greedy"]["code"] == wrong
    assert failed["methods"]["best_of_b_sampling"]["code"] == public_only
    assert failed["methods"]["dwc_v2_1"]["full_pass_rate"] is True
    assert len(report["all_items"]["paired_ci95"]) == len(mbpp.METHODS) - 1
    assert len(report["public_fail_cohort"]["paired_ci95"]) == len(mbpp.METHODS) - 1
    assert next(suite.tokenizer.completions, None) is None
    force = SimpleNamespace(**{**vars(args), "budget": 2, "force_search_all": True})
    forced_completions = [[good], [good, good], *([[good]] * 6)]
    forced = mbpp.MBPPEvaluation(model, model, provider, CodeTokenizer(forced_completions), controller, theta,
                                 revision.BaselineSettings(), force)
    selected, traces = forced.select(items[0].public)
    assert {arm: len(trace) for arm, trace in traces.items()} == {arm: 0 if arm == "clean_greedy" else 2 for arm in mbpp.METHODS}
    assert selected["best_of_b_sampling"] is traces["best_of_b_sampling"][0]
    print("PASS bit-identical cached tokens, public-only selection, generation budgets and JSON audit records", flush=True)


def check_pinned_mbpp():
    items, _ = mbpp.load_mbpp()
    rows = list(mbpp.parquet_rows(mbpp.mbpp_shard_path(), columns=["task_id", "code"]))
    references = {row["task_id"]: row["code"] for row in rows}
    assert len(items) == len(rows) == len(references) == 257
    assert {item.public.id for item in items} == references.keys()
    failures = []
    for item in items:
        task = item.public
        code, tests = references[task.id], (task.public_test, *item.hidden_tests)
        if mbpp.execute_candidate(code, task.test_imports, tests) != "pass":
            failures.append((task.id, mbpp.execute_candidate_detailed(code, task.test_imports, tests)))
    assert not failures, f"{len(items) - len(failures)}/{len(items)} reference solutions passed: {failures}"
    print("PASS 257/257 pinned MBPP reference solutions passed their full test suites", flush=True)


def check_bank_audit(bank_dir):
    report = verify_archive(DEFAULT_OUTPUT)
    assert report["rows"] == 2720 and report["splits"] == {"train": 2560, "holdout": 100, "tune": 60}
    assert report["data_sha256"] == DATA_SHA256 and report["overlap"] == 0 and report["protected_prompts"] == 23651
    if bank_dir:
        with TemporaryDirectory(prefix="dwc-bank-audit-") as directory:
            regenerated = Path(directory) / DEFAULT_OUTPUT.name
            assert export_archive(bank_dir, regenerated) == report
            assert verify_archive(regenerated) == report
            assert file_digest(regenerated) == file_digest(DEFAULT_OUTPUT)
    print("PASS independent real-bank audit for 2,720 rows against 23,651 protected prompts", flush=True)


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    torch.default_generator.manual_seed(55)
    controller, theta, checkpoint = revision.load_policy(
        str(ROOT / "results/dwc_v2_1_seed42/best.pt"), torch.device("cpu"),
    )
    assert checkpoint["schema"] == 3 and theta.numel() == 757
    tokenizer = FixtureTokenizer()
    with ExitStack() as guard:
        for obj, name in ((torch.Tensor, "backward"), (torch.autograd, "backward"), (torch.autograd, "grad")):
            guard.enter_context(patch.object(obj, name, side_effect=AssertionError("Autograd was invoked")))
        source, transfer = fixture_models()
        states = [{name: value.clone() for name, value in model.state_dict().items()} for model in (source, transfer)]
        check_fixed_and_guided(controller, theta)
        check_cohorts(source, tokenizer)
        check_revision(transfer, tokenizer, controller, theta)
        check_sandbox()
        check_mbpp(source, tokenizer, controller, theta)
        provider = UniversalContrastBasis(transfer)
        check_cache(transfer, provider.decoder, provider, tokenizer, controller, theta,
                    SimpleNamespace(max_new_tokens=8))
        assert_frozen(source, states[0])
        assert_frozen(transfer, states[1])
    if args.check_pinned_mbpp:
        check_pinned_mbpp()
    check_bank_audit(args.bank_dir)
    print("DWC-v2.1 revision CPU smoke passed with zero backward calls and unchanged backbone weights.", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank-dir", type=Path, help="Regenerate and compare the audit archive from the indexed banks")
    parser.add_argument("--check-pinned-mbpp", action="store_true", help="Grade all pinned MBPP reference solutions")
    args = parser.parse_args(argv)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error('Run the CPU smoke test with CUDA_VISIBLE_DEVICES=""')
    run(args)


if __name__ == "__main__":
    main()

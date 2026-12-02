"""Evaluate DWC-v2.1 code generation with a single public MBPP test per task."""

import argparse
import ast
import builtins
from dataclasses import dataclass
from functools import partial
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from textwrap import dedent

import torch

from .dwc_v2_controller import ANCHORS, NoisePlan, edit_basis, elitist_es
from .dwc_v2_data import digest, file_digest, json_digest, pad_token, parquet_rows, tokenize_anchors
from .dwc_v2_training import output_lock
from .eval_dwc_v2 import paired_ci, write_json
from .eval_dwc_v2_revision import AnchorKL, BaselineSettings, load_backbone, load_policy, read_source_tuning, sparse_es
from .eval_dwc_v2_transfer import TRANSFER_MODELS


MBPP_REPO = "google-research-datasets/mbpp"
MBPP_REVISION = "4bb6404fdc6cacfda99d4ac4205087b89d32030c"
MBPP_SHARD = "sanitized/test-00000-of-00001.parquet"
MBPP_ITEMS = 257
METHODS = ("clean_greedy", "best_of_b_sampling", "elitist_es", "sparse_es_credit", "dwc_v2_1")
PASS_METRICS = ("public_pass_rate", "hidden_pass_rate", "full_pass_rate")
SAMPLE_TEMPERATURE = .6
SAMPLE_TOP_P = .95
EXECUTION_TIMEOUT = 2.
PASS_EXIT, ASSERT_EXIT = 200, 201


# Install OS restrictions before compiling or executing any candidate. Landlock
# permits reads from the standard library only. The syscall filter also confines
# code loaded via native modules, including process creation and network calls.
SANDBOX_SCRIPT = r"""
import ctypes as c
import errno
import json
import os
import random
import resource
import sys
import sysconfig


def restrict():
    if os.uname().sysname != "Linux" or os.uname().machine not in ("x86_64", "aarch64"):
        raise RuntimeError("The MBPP sandbox requires Linux on x86_64 or aarch64")
    resource.setrlimit(resource.RLIMIT_AS, (256 * 1024**2,) * 2)
    resource.setrlimit(resource.RLIMIT_CPU, (1, 2))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
    libc = c.CDLL(None, use_errno=True)
    seccomp = c.CDLL("libseccomp.so.2")
    create_ruleset, add_rule, restrict_self = 444, 445, 446
    abi = libc.syscall(create_ruleset, 0, 0, 1)
    if abi < 3:
        raise RuntimeError("The MBPP sandbox requires Landlock ABI 3 or later")

    class PathRule(c.Structure):
        _pack_ = 1
        _fields_ = [("access", c.c_uint64), ("fd", c.c_int32)]

    access = c.c_uint64((1 << 15) - 1)
    rules = libc.syscall(create_ruleset, c.byref(access), c.sizeof(access), 0)
    if rules < 0:
        raise OSError(c.get_errno(), "Landlock ruleset")
    stdlib = os.open(sysconfig.get_path("stdlib"), os.O_PATH | os.O_DIRECTORY)
    try:
        # READ_FILE and READ_DIR. Write, execute and directory mutation stay disabled.
        if libc.syscall(add_rule, rules, 1, c.byref(PathRule(12, stdlib)), 0) < 0:
            raise OSError(c.get_errno(), "Landlock standard library rule")
        if libc.prctl(38, 1, 0, 0, 0) < 0 or libc.syscall(restrict_self, rules, 0) < 0:
            raise OSError(c.get_errno(), "Landlock restriction")
    finally:
        os.close(stdlib)
        os.close(rules)

    seccomp.seccomp_init.argtypes = [c.c_uint32]
    seccomp.seccomp_init.restype = c.c_void_p
    seccomp.seccomp_syscall_resolve_name.argtypes = [c.c_char_p]
    seccomp.seccomp_rule_add.argtypes = [c.c_void_p, c.c_uint32, c.c_int, c.c_uint]
    seccomp.seccomp_load.argtypes = [c.c_void_p]
    seccomp.seccomp_release.argtypes = [c.c_void_p]
    ctx = seccomp.seccomp_init(0x00050000 | errno.EPERM)
    if not ctx:
        raise RuntimeError("Could not initialize the MBPP syscall filter")
    try:
        allowed = (
            "read", "write", "close", "stat", "lstat", "fstat", "newfstatat", "statx", "openat", "lseek", "pread64",
            "access", "faccessat", "faccessat2",
            "getdents64", "fcntl", "mmap", "mprotect", "munmap", "mremap", "madvise", "brk", "futex",
            "rt_sigaction", "rt_sigprocmask", "rt_sigreturn", "sigaltstack", "getpid", "gettid", "getrandom",
            "getcwd", "readlink", "readlinkat", "clock_gettime", "clock_getres", "nanosleep", "clock_nanosleep",
            "sched_yield", "exit", "exit_group",
        )
        for name in allowed:
            number = seccomp.seccomp_syscall_resolve_name(name.encode())
            if number >= 0 and seccomp.seccomp_rule_add(ctx, 0x7fff0000, number, 0) != 0:
                raise RuntimeError("Could not add syscall rule for " + name)
        if seccomp.seccomp_load(ctx) != 0:
            raise RuntimeError("Could not enable the MBPP syscall filter")
    finally:
        seccomp.seccomp_release(ctx)


def run_request():
    request = json.load(sys.stdin)
    status = os.dup(1)
    with open(os.devnull, "wb") as sink:
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
    try:
        restrict()
    except Exception as error:
        os.write(status, ("setup error: " + str(error)).encode())
        sys.exit(1)
    os.write(status, b"ready\n")
    os.close(status)

    random.seed(0)
    namespace = {"__name__": "__candidate__"}
    finish = os._exit
    try:
        for statement in request["test_imports"]:
            exec(compile(statement, "<test import>", "exec"), namespace)
        exec(compile(request["code"], "<candidate>", "exec"), namespace)
    except BaseException:
        finish(202)
    try:
        for test in request["tests"]:
            exec(compile(test, "<unit test>", "exec"), namespace)
    except AssertionError:
        finish(201)
    except BaseException:
        finish(202)
    finish(200)


run_request()
"""


@dataclass(frozen=True, slots=True)
class PublicTask:
    id: int
    prompt: str
    test_imports: tuple[str, ...]
    public_test: str


@dataclass(frozen=True, slots=True)
class MBPPItem:
    public: PublicTask
    hidden_tests: tuple[str, ...]

    def __post_init__(self):
        if len(self.hidden_tests) < 2:
            raise ValueError(f"MBPP task {self.public.id} requires at least two held-out tests")


@dataclass(frozen=True)
class Candidate:
    code: str
    public_reward: float
    anchor_kl: float = 0.

    def objective(self, penalty):
        return self.public_reward - penalty * self.anchor_kl


def load_mbpp(*, local_files_only=True):
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(MBPP_REPO, MBPP_SHARD, repo_type="dataset", revision=MBPP_REVISION,
                                local_files_only=local_files_only))
    items = []
    columns = ("task_id", "prompt", "test_imports", "test_list")
    for row in parquet_rows(path, columns=list(columns)):
        public, *held_out = row["test_list"]
        task = PublicTask(row["task_id"], row["prompt"], tuple(row["test_imports"] or ()), public)
        items.append(MBPPItem(task, tuple(held_out)))
    if len(items) != MBPP_ITEMS or len({item.public.id for item in items}) != MBPP_ITEMS:
        raise ValueError("Expected the full pinned 257-item sanitized MBPP test split")
    return items, file_digest(path)


def function_prompt(task):
    example = "\n".join((*task.test_imports, task.public_test))
    return ("Write a Python function that solves the task below. Return the Python implementation.\n\n"
            f"{task.prompt.strip()}\n\nPublic test:\n{example}\n\nPython implementation:\n")


FENCE = re.compile(r"^[ \t]*```(?:python|py)?[ \t]*\n(.*?)(?:^[ \t]*```[ \t]*(?:\n|$)|\Z)", re.I | re.M | re.S)
TRAILER = re.compile(r"^(?:assert\b|print\s*\(|if\s+__name__\s*==)")
DEFINITION = re.compile(r"^(?:async\s+def\b|def\b|class\b|import\b|from\b|@)")
FUNCTION_NODES = (ast.FunctionDef, ast.AsyncFunctionDef)


def extract_code(text):
    fence = FENCE.search(text)
    code = dedent(fence.group(1) if fence else text).strip("\n")
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        # A prose paragraph after a complete definition can make the full
        # continuation invalid. Preserve malformed Python definitions for grading.
        lines = code.splitlines(keepends=True)
        index = (error.lineno or 1) - 1
        if not 0 < index < len(lines) or DEFINITION.match(lines[index]):
            return code.strip()
        line = lines[index]
        if not TRAILER.match(line) and (line.startswith((" ", "\t")) or lines[index - 1].strip()):
            return code.strip()
        prefix = "".join(lines[:index])
        try:
            tree = ast.parse(prefix)
        except SyntaxError:
            return code.strip()
        if not any(isinstance(node, FUNCTION_NODES) for node in tree.body):
            return code.strip()
        code = prefix
    lines = code.splitlines()
    defined = False
    for node in tree.body:
        if defined and (TRAILER.match(lines[node.lineno - 1]) or
                        isinstance(node, ast.Expr) and isinstance(node.value, (ast.Constant, ast.Name))):
            return "\n".join(lines[:node.lineno - 1]).strip()
        defined |= isinstance(node, FUNCTION_NODES)
    return code.strip()


def target_function(public_test, test_imports):
    imported = set()
    for statement in test_imports:
        for node in ast.walk(ast.parse(statement)):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                imported.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
    calls = {node.func.id for node in ast.walk(ast.parse(public_test))
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)} - imported
    names = calls.difference(vars(builtins)) or calls
    if len(names) != 1:
        raise ValueError("The public test must identify one target function")
    return names.pop()


def execute_candidate(code, test_imports, tests):
    payload = json.dumps({"code": code, "test_imports": test_imports, "tests": tests})
    with TemporaryDirectory(prefix="dwc-mbpp-") as workdir:
        try:
            result = subprocess.run(
                [sys.executable, "-I", "-S", "-B", "-W", "error", "-c", SANDBOX_SCRIPT],
                input=payload, text=True, capture_output=True, timeout=EXECUTION_TIMEOUT, cwd=workdir,
                env={"PATH": "", "CUDA_VISIBLE_DEVICES": ""},
            )
        except subprocess.TimeoutExpired:
            return "runtime"
    if result.stdout != "ready\n":
        raise RuntimeError(f"Could not initialize the MBPP sandbox: {result.stdout.strip() or result.stderr.strip()}")
    return {PASS_EXIT: "pass", ASSERT_EXIT: "assertion"}.get(result.returncode, "runtime")


def public_reward(code, public_test, test_imports):
    """Grade one public test, with only its imports and assertion available."""
    if not code:
        return 0.
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return 0.
    target = target_function(public_test, test_imports)
    if not any(isinstance(node, FUNCTION_NODES) and node.name == target for node in tree.body):
        return 0.
    result = execute_candidate(code, test_imports, (public_test,))
    return {"runtime": .25, "assertion": .50, "pass": 1.}[result]


def grade_selected(candidate, item):
    public = candidate.public_reward == 1.
    hidden = full = False
    if candidate.code:
        imports = item.public.test_imports
        hidden = execute_candidate(candidate.code, imports, item.hidden_tests) == "pass"
        full = execute_candidate(candidate.code, imports, (item.public.public_test, *item.hidden_tests)) == "pass"
    return dict(zip(PASS_METRICS, (public, hidden, full), strict=True))


class MBPPEvaluation:
    def __init__(self, model, decoder, provider, tokenizer, controller, theta, settings, args):
        self.model, self.decoder, self.provider, self.tokenizer = model, decoder, provider, tokenizer
        self.controller, self.theta, self.settings, self.args = controller, theta, settings, args
        self.device = decoder.lm_head.weight.device
        self.padding = pad_token(tokenizer)
        self.anchors = AnchorKL(decoder, tokenize_anchors(tokenizer, ANCHORS), self.padding)

    @torch.no_grad()
    def generate_tokens(self, ids, *, use_cache=True, samples=None):
        sampling = samples is not None
        return self.model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=self.args.max_new_tokens,
            pad_token_id=self.padding, use_cache=use_cache, do_sample=sampling, num_return_sequences=samples or 1,
            temperature=SAMPLE_TEMPERATURE if sampling else 1., top_p=SAMPLE_TOP_P if sampling else 1.,
            top_k=0 if sampling else None, num_beams=1, return_dict_in_generate=False,
        )

    def candidates(self, generated, prompt_width, task):
        codes = self.tokenizer.batch_decode(generated[:, prompt_width:], skip_special_tokens=True,
                                            clean_up_tokenization_spaces=False)
        return [Candidate(code, public_reward(code, task.public_test, task.test_imports))
                for code in map(extract_code, codes)]

    def search_weights(self, task, ids, clean, editor, run):
        candidates = [clean]

        def feedback(pose):
            if len(pose) != 1:
                raise ValueError("MBPP weight-space search requires one trial")
            editor.coefficients = pose.to(self.decoder.lm_head.weight.dtype)
            try:
                generated = self.generate_tokens(ids)
            finally:
                editor.coefficients = None
            candidate, = self.candidates(generated, ids.shape[1], task)
            kl = self.anchors.measure(editor, pose).item()
            scored = Candidate(candidate.code, candidate.public_reward, kl)
            candidates.append(scored)
            return pose.new_tensor([scored.objective(self.args.kl_penalty) - clean.public_reward])

        run(feedback)
        if len(candidates) != self.args.budget + 1:
            raise RuntimeError("Weight-space generation count differs from the declared budget")
        return max(candidates, key=lambda c: c.objective(self.args.kl_penalty))

    @torch.no_grad()
    def select(self, task: PublicTask):
        if type(task) is not PublicTask:
            raise TypeError("Code selection requires a public MBPP task")
        ids = torch.tensor([self.tokenizer.encode(function_prompt(task), add_special_tokens=True)], device=self.device)
        clean, = self.candidates(self.generate_tokens(ids), ids.shape[1], task)
        selected = dict.fromkeys(METHODS, clean)
        queries = dict.fromkeys(METHODS, 0)
        if clean.public_reward == 1. and not self.args.force_search_all:
            return selected, queries

        budget = self.args.budget
        seed = int(json_digest((self.args.seed, task.id, "mbpp"))[:16], 16)
        devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.default_generator.manual_seed(seed)
            if devices:
                torch.cuda.default_generators[self.device.index].manual_seed(seed)
            generated = self.generate_tokens(ids, samples=budget)
        samples = self.candidates(generated, ids.shape[1], task)
        if len(samples) != budget:
            raise RuntimeError("Sampling generation count differs from the declared budget")
        selected["best_of_b_sampling"] = max(samples, key=lambda c: c.public_reward)
        queries["best_of_b_sampling"] = budget

        basis = self.provider.capture(ids)
        rng = torch.Generator(device=self.device).manual_seed(seed)
        noise = NoisePlan.draw(budget, 1, basis.features.shape[:2], rng)
        methods = {
            "elitist_es": partial(elitist_es, noise=noise.perturbations, radius=self.settings.es_radius),
            "sparse_es_credit": partial(sparse_es, noise=noise, radius=self.settings.sparse_credit_radius,
                                        credit_gain=self.settings.sparse_credit_gain),
            "dwc_v2_1": partial(self.controller.rollout, basis.features, self.theta[None], noise),
        }
        with edit_basis(basis) as editor:
            for name, run in methods.items():
                selected[name] = self.search_weights(task, ids, clean, editor, run)
                queries[name] = budget
        return selected, queries


def summarize(rows):
    count = len(rows)
    if not count:
        return {"items": 0, "results": {}, "paired_ci95": {}}
    values = {name: {key: [row["methods"][name][key] for row in rows] for key in PASS_METRICS} for name in METHODS}
    return {
        "items": count,
        "results": {name: {key: math.fsum(xs) / count for key, xs in vals.items()} for name, vals in values.items()},
        "paired_ci95": {f"dwc_v2_1_vs_{name}": {
            key: paired_ci(values["dwc_v2_1"][key], values[name][key]) for key in PASS_METRICS
        } for name in METHODS if name != "dwc_v2_1"},
    }


def evaluate(items, suite):
    # Finish selection before the held-out grading pass.
    selected = []
    for idx, item in enumerate(items, 1):
        selected.append(suite.select(item.public))
        if idx == 1 or idx % 25 == 0 or idx == len(items):
            print(f"[MBPP] selected {idx}/{len(items)} tasks", flush=True)
    rows = []
    for item, (methods, queries) in zip(items, selected, strict=True):
        results = {}
        graded = {}
        for name, candidate in methods.items():
            if candidate not in graded:
                graded[candidate] = grade_selected(candidate, item)
            results[name] = {
                **graded[candidate], "public_reward": candidate.public_reward, "anchor_kl": candidate.anchor_kl,
                "extra_generations": queries[name], "code_sha256": digest(candidate.code.encode("utf-8")),
            }
        rows.append({"id": item.public.id, "methods": results})
    failed = [row for row in rows if not row["methods"]["clean_greedy"]["public_pass_rate"]]
    return {
        "all_items": summarize(rows), "public_fail_cohort": summarize(failed), "per_item": rows,
        "generation_ledger": {
            "common_clean_generations": len(rows),
            "extra_generations": {name: sum(row["methods"][name]["extra_generations"] for row in rows) for name in METHODS},
        },
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="minicpm5_1b", choices=("minicpm5_1b", *TRANSFER_MODELS))
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", required=True, metavar="PATH")
    parser.add_argument("--out-json", required=True, type=Path)
    parser.add_argument("--source-tuning-json", type=Path)
    parser.add_argument("--download-data", action="store_true")
    parser.add_argument("--budget", type=int, default=10)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--kl-penalty", type=float, default=.05)
    parser.add_argument("--force-search-all", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)
    if min(args.budget, args.max_new_tokens) < 1 or args.kl_penalty < 0. or not math.isfinite(args.kl_penalty):
        parser.error("Expected a positive budget and token limit and a finite nonnegative KL coefficient")
    if args.model_dir is not None and args.model != "minicpm5_1b":
        parser.error("--model-dir is supported for the source decoder")
    return args


def main(argv=None):
    from transformers import __version__ as transformers_version

    args = parse_args(argv)
    with output_lock(args.out_json.parent):
        if args.out_json.exists():
            raise FileExistsError(f"Choose a new output file: {args.out_json}")
        if execute_candidate("", (), ()) != "pass":
            raise RuntimeError("The MBPP sandbox failed its startup check")
        device = torch.device(args.device)
        controller, theta, checkpoint = load_policy(args.checkpoint, device)
        source = read_source_tuning(args.source_tuning_json, checkpoint) if args.source_tuning_json else None
        settings = BaselineSettings(**(source["settings"] if source else {}))
        items, shard_sha = load_mbpp(local_files_only=not args.download_data)
        model, decoder, provider, tokenizer, identity = load_backbone(args.model, device, args.model_dir)
        suite = MBPPEvaluation(model, decoder, provider, tokenizer, controller, theta, settings, args)
        report = {
            **identity, "torch": str(torch.__version__), "transformers": transformers_version, "checkpoint": checkpoint,
            "dataset": [MBPP_REPO, MBPP_REVISION, "sanitized", "test"], "dataset_sha256": shard_sha,
            "seed": args.seed, "budget": args.budget, "trials": 1, "max_new_tokens": args.max_new_tokens,
            "kl_penalty": args.kl_penalty, "force_search_all": args.force_search_all, "use_cache": True,
            "sampling": {"temperature": SAMPLE_TEMPERATURE, "top_p": SAMPLE_TOP_P},
            "settings": {"es_radius": settings.es_radius, "sparse_credit_radius": settings.sparse_credit_radius,
                         "sparse_credit_gain": settings.sparse_credit_gain,
                         "source_tuning_sha256": file_digest(args.source_tuning_json) if source else None},
            **evaluate(items, suite),
        }
        write_json(args.out_json, report)


if __name__ == "__main__":
    main()

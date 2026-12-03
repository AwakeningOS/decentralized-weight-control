"""Zero-shot evaluation of a schema-3 DWC policy on pinned text decoders."""

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

import torch

from .dwc_v2_architectures import TextDecoder, UniversalContrastBasis
from .dwc_v2_controller import ANCHORS, DEFAULT_KL_PENALTY, POSE_BATCH
from .dwc_v2_data import (OFFICIAL, OFFICIAL_FORMATS, OFFICIAL_SHARDS, file_digest, official_checksum,
                          official_examples, pad_token, swag_examples, tokenize_anchors)
from .dwc_v2_training import SCHEMA, output_lock
from .eval_dwc_v2 import (KL_MATCHED_ES_RADIUS, METRICS, BaselineSettings, Evaluation, checkpoints, geometry,
                          pooled_results, write_json)


@dataclass(frozen=True)
class ModelRevision:
    repo: str
    revision: str
    modeling_files: tuple[str, ...] = ()
    multimodal: bool = False


TRANSFER_MODELS = {
    "granite4_1_3b": ModelRevision("ibm-granite/granite-4.1-3b-base", "dacb9cb9157bec98e99b09f285c92a4d58405c96"),
    "qwen3_5_2b": ModelRevision("Qwen/Qwen3.5-2B-Base", "b1485b2fa6dfa1287294f269f5fb618e03d52d7c", multimodal=True),
    "lfm3_1_7b": ModelRevision("LiquidAI/LFM3-1.7B-Base", "7bca5038823c0d0f14efe06439109354a10e014c",
                               ("configuration_lfm3.py", "modeling_lfm3.py", "lfm3_conv.py")),
}


def load_assets(spec, *, local_files_only=True):
    """Resolve the pinned config, tokenizer, and any custom source files."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig, AutoTokenizer

    hub = dict(revision=spec.revision, local_files_only=local_files_only)
    source = Path(hf_hub_download(spec.repo, "config.json", **hub)).parent
    for name in spec.modeling_files:
        hf_hub_download(spec.repo, name, **hub)
    custom_code = bool(spec.modeling_files)
    config = AutoConfig.from_pretrained(source, local_files_only=True, trust_remote_code=custom_code)
    tokenizer = AutoTokenizer.from_pretrained(spec.repo, config=config, trust_remote_code=custom_code, **hub)
    return source, config, tokenizer


_LFM3_IMPORT = Lock()


def lfm3_model_class(config, source):
    from transformers import integrations
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    def resolve():
        return get_class_from_dynamic_module(config.auto_map["AutoModelForCausalLM"], str(source), local_files_only=True)

    # Transformers 5.14.1 lacks this optional decorator. Keep the published
    # source's own PyTorch fallbacks and restore the import namespace immediately.
    name = "use_kernel_func_from_hub_with_fallback"
    with _LFM3_IMPORT:
        if hasattr(integrations, name):
            return resolve()
        setattr(integrations, name, lambda *_: lambda function: function)
        try:
            return resolve()
        finally:
            delattr(integrations, name)


def model_factory(spec, config, source):
    from transformers import AutoModelForCausalLM, AutoModelForMultimodalLM

    if spec.modeling_files:
        return lfm3_model_class(config, source)
    return AutoModelForMultimodalLM if spec.multimodal else AutoModelForCausalLM


def load_model(spec, config, source, device):
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    factory = model_factory(spec, config, source)
    return factory.from_pretrained(source, config=config, local_files_only=True, dtype=dtype,
                                   attn_implementation="sdpa").to(device).eval().requires_grad_(False)


class TransferEvaluation(Evaluation):
    """Reuse both evaluation tiers with target-specific prompt bases and logits."""

    def __init__(self, model, tokenizer, policies, tuning, args):
        self.model = TextDecoder.from_model(model)
        self.tokenizer = tokenizer
        self.device = self.model.lm_head.weight.device
        self.checkpoints, self.legacy_checkpoints = policies, {}
        self.legacy = None
        self.tuning, self.args = tuning, args
        modes = {geometry(policy.ablation) for policy, _ in policies.values()} | {"none"}
        self.providers = {mode: UniversalContrastBasis(model, mode) for mode in sorted(modes)}
        self.anchors = tokenize_anchors(tokenizer, ANCHORS)
        self.padding = pad_token(tokenizer)


def load_policies(specs, device):
    policies, _, metadata = checkpoints(SimpleNamespace(checkpoint=specs, legacy_checkpoint=()), device)
    return policies, metadata


def load_tuning(args, metadata):
    if args.tuning_json is None:
        settings = BaselineSettings()
        return settings, {"source": "fixed_defaults", **asdict(settings)}
    report = json.loads(args.tuning_json.read_bytes())
    if report.get("kl_penalty") != args.kl_penalty or report.get("budgets") != list(args.budgets):
        raise ValueError("Transfer evaluation requires the tuning verifier and feedback budgets to match")
    if any(checkpoint["data_sha256"] != report.get("data_sha256") for checkpoint in metadata.values()):
        raise ValueError("The tuning split must come from the checkpoint's data partition")
    settings = BaselineSettings(**{k: report[k] for k in BaselineSettings.__annotations__})
    return settings, report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=TRANSFER_MODELS, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", required=True, action="append", metavar="NAME=PATH")
    parser.add_argument("--out-json", required=True, type=Path)
    tiers = parser.add_mutually_exclusive_group()
    tiers.add_argument("--tier1-only", action="store_true")
    tiers.add_argument("--tier2-only", action="store_true")
    parser.add_argument("--benchmarks", nargs="+", choices=OFFICIAL, default=list(OFFICIAL))
    parser.add_argument("--prompt-format", choices=OFFICIAL_FORMATS, default="mc_letter")
    parser.add_argument("--kl-penalty", type=float, default=DEFAULT_KL_PENALTY)
    parser.add_argument("--tier2-items", type=int, default=100)
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--budgets", nargs="+", type=int, default=[10, 20])
    parser.add_argument("--pose-batch", type=int, default=POSE_BATCH)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--tuning-json", type=Path, help="MiniCPM tuning results for this verifier and budget")
    parser.add_argument("--skip-baselines", action="store_true")
    args = parser.parse_args(argv)
    args.budgets = tuple(sorted(set(args.budgets)))
    if args.trials < 1 or args.pose_batch < 1 or args.tier2_items < 0 or any(b < 2 or b % 2 for b in args.budgets):
        parser.error("Expected positive trials and pose batch, nonnegative cohort size and positive even budgets")
    if not math.isfinite(args.kl_penalty) or args.kl_penalty < 0.:
        parser.error("--kl-penalty must be finite and nonnegative")
    if len(set(args.benchmarks)) != len(args.benchmarks):
        parser.error("Each benchmark may be specified once")
    return args


def evaluate_benchmarks(suite, entries, *, on_result=None):
    args = suite.args
    results = {}
    for benchmark, rows in entries.items():
        tier1 = not args.tier2_only and benchmark != "swag20"
        guided = 0 if args.tier1_only else (20 if benchmark == "swag20" else args.tier2_items)
        results[benchmark] = suite.evaluate(benchmark, rows, tier1=tier1, guided_items=guided)
        if benchmark == "swag20":
            results[benchmark]["prompt_format"] = "continuation"
        else:
            results[benchmark].update(prompt_format=args.prompt_format, dataset_revision=OFFICIAL_SHARDS[benchmark][1],
                                      records_sha256=official_checksum(benchmark, args.prompt_format))
        if on_result is not None:
            on_result(benchmark, results[benchmark])
    return results, pooled_results(results, suite.checkpoints, {}, args.budgets)


def main(argv=None):
    from transformers import __version__ as transformers_version

    args = parse_args(argv)
    with output_lock(args.out_json.parent):
        if args.out_json.exists():
            raise FileExistsError(f"Choose a new output file: {args.out_json}")
        device = torch.device(args.device)
        policies, metadata = load_policies(args.checkpoint, device)
        tuning, tuning_report = load_tuning(args, metadata)
        spec = TRANSFER_MODELS[args.model]
        source, config, tokenizer = load_assets(spec)
        model = load_model(spec, config, source, device)
        suite = TransferEvaluation(model, tokenizer, policies, tuning, args)
        report = {
            "model": [spec.repo, spec.revision], "config_sha256": file_digest(source / "config.json"),
            "tokenizer_sha256": file_digest(source / "tokenizer.json"),
            "modeling_sha256": {name: file_digest(source / name) for name in spec.modeling_files},
            "transformers": transformers_version, "torch": str(torch.__version__), "attention": "sdpa",
            "dtype": str(suite.model.lm_head.weight.dtype), "device": str(device), "controller_schema": SCHEMA,
            "checkpoints": metadata, "metrics_order": METRICS, "pairs": {}, "trials": args.trials,
            "budgets": args.budgets, "pose_batch": args.pose_batch, "seed": args.seed, "tuning": tuning_report,
            "prompt_format": args.prompt_format, "kl_penalty": args.kl_penalty,
            "feedback": "gold margin gain - kl_penalty * anchor KL" if args.kl_penalty else "gold margin gain",
            "elitist_es_kl_matched_radius": KL_MATCHED_ES_RADIUS, "cohort_size_per_official_task": args.tier2_items,
        }

        def save_benchmark(benchmark, result):
            report["pairs"][benchmark] = result
            write_json(args.out_json, report)
            print(f"Evaluated {benchmark}", flush=True)

        entries = {name: official_examples(tokenizer, name, args.prompt_format) for name in args.benchmarks}
        if not args.tier1_only:
            entries["swag20"] = ((row, False) for row in swag_examples(tokenizer))
        _, report["pooled"] = evaluate_benchmarks(suite, entries, on_result=save_benchmark)
        write_json(args.out_json, report)


if __name__ == "__main__":
    main()

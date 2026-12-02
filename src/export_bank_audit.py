"""Export and independently verify the pinned DWC-v2.1 contrastive partition."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

if __package__:
    from .dwc_v2_data import (
        BANKS, HOLDOUT_PER_BANK, MAX_LENGTH, MIN_PROTECTED_PROMPTS, ROOT, TOKENIZER_SHA, TRAIN_PER_BANK, TUNE_PER_BANK,
        PromptExclusions, _parse_bank_row, benchmark_exclusions, digest, load_banks, model_source, words,
    )
else:
    from dwc_v2_data import (
        BANKS, HOLDOUT_PER_BANK, MAX_LENGTH, MIN_PROTECTED_PROMPTS, ROOT, TOKENIZER_SHA, TRAIN_PER_BANK, TUNE_PER_BANK,
        PromptExclusions, _parse_bank_row, benchmark_exclusions, digest, load_banks, model_source, words,
    )


DEFAULT_OUTPUT = ROOT / "data" / "decontaminated_10banks_split.jsonl.gz"
DATA_SHA256 = "7e3faad467f9a5f062ad30dbe5d6e1e40308c4c14346bcb36ad9ab3e6a691fab"
PROTECTED_SHA256 = "838922c1db681a261be64cb60425179329c4b2c685d1cec4b9f3a65618036e3e"
SPLIT_SIZES = {"holdout": HOLDOUT_PER_BANK, "tune": TUNE_PER_BANK, "train": TRAIN_PER_BANK}
FORMAT_VERSION = 1


def audit_order():
    for bank in BANKS:
        for split, size in SPLIT_SIZES.items():
            for _ in range(size):
                yield bank, split


def row_record(example, split, raw, tokenizer):
    prompt = tokenizer.decode(list(example.prompt), skip_special_tokens=True)
    choices = [tokenizer.decode(list(seq[example.cut:]), skip_special_tokens=True) for seq in example.sequences]
    return {
        "bank": example.bank, "split": split, "id": example.id, "cut": example.cut,
        "gold": example.gold, "mc_letter": example.mc_letter, "prompt_sha256": digest(prompt.encode("utf-8")),
        "prompt_text": prompt, "choices_text": choices, "raw_jsonl": raw.decode("utf-8"),
    }


def verify_rows(records, tokenizer, exclusions):
    checksum = hashlib.sha256(exclusions.digest.encode())
    vocab_size = tokenizer.get_vocab_size()
    ids, prompts = set(), set()
    sizes = Counter()
    for (bank, split), record in zip(audit_order(), records, strict=True):
        raw = record["raw_jsonl"].encode("utf-8")
        example = _parse_bank_row(json.loads(raw), bank, vocab_size)
        if example is None or max(map(len, example.sequences)) > MAX_LENGTH:
            raise ValueError(f"Ineligible bank row {record['id']}")
        expected = row_record(example, split, raw, tokenizer)
        if (record != expected or type(record["cut"]) is not int
                or type(record["gold"]) is not int or type(record["mc_letter"]) is not bool):
            raise ValueError(f"Export fields differ from the original row {example.id}")
        prompt = record["prompt_text"]
        normalized = words(prompt)
        if not normalized or example.id in ids or normalized in prompts:
            raise ValueError(f"Duplicate or empty row {example.id}")
        if len(set(example.sequences)) != len(example.sequences):
            raise ValueError(f"Duplicate choices at {example.id}")
        if exclusions.matches(prompt):
            raise ValueError(f"Protected benchmark prompt found in {example.id}")
        ids.add(example.id)
        prompts.add(normalized)
        sizes[split] += 1
        checksum.update(raw)
        checksum.update(repr(example.prompt).encode())
    checksum.update(repr((TRAIN_PER_BANK, HOLDOUT_PER_BANK, TUNE_PER_BANK, MAX_LENGTH, TOKENIZER_SHA)).encode())
    fingerprint = checksum.hexdigest()
    if fingerprint != DATA_SHA256:
        raise ValueError(f"Bank fingerprint mismatch. Recomputed {fingerprint}, expected {DATA_SHA256}")
    return {
        "rows": len(ids), "splits": dict(sizes), "data_sha256": fingerprint,
        "protected_prompts": exclusions.count, "protected_sha256": exclusions.digest, "overlap": 0,
        "tokenizer_sha256": TOKENIZER_SHA,
    }


def read_evidence(evidence):
    from tokenizers import Tokenizer

    if evidence["format"] != FORMAT_VERSION:
        raise ValueError("Unsupported bank audit format")
    raw_tokenizer = evidence["tokenizer_json"]
    if digest(raw_tokenizer.encode("utf-8")) != TOKENIZER_SHA:
        raise ValueError("Bank audit tokenizer SHA-256 mismatch")
    exclusions = PromptExclusions(" ".join(phrase) for phrase in evidence["protected_phrases"])
    if exclusions.count != MIN_PROTECTED_PROMPTS or exclusions.digest != PROTECTED_SHA256:
        raise ValueError("The audit requires the exact pinned set of 23,651 normalized benchmark prompts")
    return Tokenizer.from_str(raw_tokenizer), exclusions


def verify_archive(path):
    """Recompute the historical hash, decoded fields and overlap from the archive alone."""
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        records = map(json.loads, stream)
        first = next(records, None)
        if first is None or "audit" not in first:
            raise ValueError("Missing bank audit evidence")
        tokenizer, exclusions = read_evidence(first.pop("audit"))

        def rows():
            yield first
            yield from records

        return verify_rows(rows(), tokenizer, exclusions)


def export_archive(bank_dir, path, model_dir=None):
    from transformers import AutoTokenizer

    if __package__:
        from .dwc_v2_training import atomic_write, output_lock
    else:
        from dwc_v2_training import atomic_write, output_lock

    source = model_source("minicpm5_1b", model_dir)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    exclusions = benchmark_exclusions()
    raw_rows = {}

    def collect(example, raw):
        prompt = tokenizer.decode(example.prompt, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        raw_rows[example.id] = (raw, prompt)

    banks = load_banks(bank_dir, source, tokenizer, exclusions, on_selected=collect)
    if banks.fingerprint != DATA_SHA256:
        raise ValueError(f"The bank partition has SHA-256 {banks.fingerprint}, expected {DATA_SHA256}")
    evidence = {
        "format": FORMAT_VERSION,
        # Preserve bytes across decoding. Reading as text can normalize line endings.
        "tokenizer_json": (source / "tokenizer.json").read_bytes().decode("utf-8"),
        "protected_phrases": sorted(exclusions.short | {phrase for group in exclusions.long.values() for phrase in group}),
    }
    decoder, protected = read_evidence(evidence)
    rows = []
    for bank in BANKS:
        for split in SPLIT_SIZES:
            for example in banks.pools[split][bank]:
                raw, prompt = raw_rows[example.id]
                record = row_record(example, split, raw, decoder)
                if record["prompt_text"] != prompt:
                    raise ValueError(f"Audit decoding differs from the training filter for {example.id}")
                rows.append(record)
    report = verify_rows(rows, decoder, protected)

    def write(stream):
        with gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as compressed:
            for i, row in enumerate(rows):
                entry = {**row, "audit": evidence} if i == 0 else row
                compressed.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n")

    with output_lock(path.parent):
        if path.exists():
            raise FileExistsError(f"Choose a new output file: {path}")
        atomic_write(path, write)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--bank-dir", type=Path, help="Indexed MiniCPM5-1B source banks")
    modes.add_argument("--verify", type=Path, help="Verify an exported archive using its embedded evidence")
    parser.add_argument("--model-dir", type=Path, help="Local MiniCPM5-1B tokenizer snapshot for export")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    report = verify_archive(args.verify) if args.verify else export_archive(args.bank_dir, args.output, args.model_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

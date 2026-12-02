"""Pinned evaluation splits and balanced, indexed contrastive training data."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
import random
import re
from string import ascii_uppercase
import struct
import unicodedata


ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "minicpm5_1b": ("openbmb/MiniCPM5-1B-Base", "777abd79fbb0d0d60c7c7b6d69d3f2c904b2f987"),
    "qwen25_1_5b": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
    "qwen25_3b": ("Qwen/Qwen2.5-3B", "3aab1f1954e9cc14eb9509a215f9e5ca08227a9b"),
}
OFFICIAL_SHARDS = {
    "arc_challenge": ("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453", "ARC-Challenge/test"),
    "openbookqa": ("allenai/openbookqa", "388097ea7776314e93a529163e0fea805b8a6454", "main/test"),
    "hellaswag": ("Rowan/hellaswag", "218ec52e09a7e7462a5400043bb9a69a41d06b76", "data/validation"),
}
# Hash the ordered (ID, prompt, gold index, choice texts) tuples before tokenizing.
OFFICIAL = {
    "arc_challenge": (1172, "59a92b9bdc1d4f11c68e006c71147aaafd1ff801190faf0503a4ac56b09a73b0"),
    "openbookqa": (500, "5999123beb840e7b0a9def6eff054396fad178feb2390e32f434aa036b6cb2a5"),
    "hellaswag": (1000, "aa132fcb8911c55c303a76a27f330a4da8a8ad0af6fd9c241fbc9cda80cc12c1"),
}
OFFICIAL_FORMATS = ("continuation", "mc_letter")
MC_LETTER_SHA256 = {
    "arc_challenge": "42cb6eee236c9292466a86949b11fe64c9306a94205609e769f0bef42a36be3b",
    "openbookqa": "d06f93e78f14d46efe30543626e5d4c66369654d97090d50fe5de090414264f1",
    "hellaswag": "ce74eaec90be9b6e485f035c2b3df215ef6e699ccc855618640533144feb0d91",
}
TOKENIZER_SHA = "3e065a558a034185fe299917b398685c1facd0169a9eea1e629eb30c171fed81"
MIN_PROTECTED_PROMPTS = 23_651
MAX_LENGTH = 256
TRAIN_PER_BANK = 256
HOLDOUT_PER_BANK = 10
TUNE_PER_BANK = 6
BANKS = {
    "sciq": ("mc_letter", (4,), "sciq/"),
    "qasc": ("mc_cont", (8,), "qasc/"),
    "race": ("mc_letter", (4,), "race/"),
    "stem_medmcqa": ("mc_letter", (4,), "medmcqa/"),
    "wino": ("mc_cont", (2,), "wino/"),
    "boolq": ("binary", (2,), "boolq/"),
    "mnli": ("mc_label", (3,), "mnli/"),
    "anli": ("mc_label", (3,), "anli/"),
    "gsm_contrast": ("cot_contrast", (2, 3), "gsm_c/gsm/main/train-"),
    "math_contrast": ("cot_contrast", (2, 3), "math_c/numina_math/"),
}
EXCLUDED = re.compile(
    r"(?:^|[^a-z0-9])(?:ai2[_-]?arc|arc(?:[_-]?(?:challenge|easy))?|open[_-]?book[_-]?qa|obqa|"
    r"hella(?:[_-]?swag)?|swag)(?:[^a-z]|$)", re.I,
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_digest(value):
    return digest(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode())


def file_digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@dataclass(frozen=True)
class DecisionExample:
    id: str
    sequences: tuple[tuple[int, ...], ...]
    cut: int
    gold: int
    bank: str = ""
    mc_letter: bool = False

    def __post_init__(self):
        if len(self.sequences) < 2 or type(self.gold) is not int or not 0 <= self.gold < len(self.sequences):
            raise ValueError(f"{self.id} requires at least two choices with an indexed gold choice")
        prefix = self.sequences[0][:self.cut]
        if self.cut < 1 or any(len(seq) <= self.cut or seq[:self.cut] != prefix for seq in self.sequences):
            raise ValueError(f"{self.id} has an invalid or mismatched scoring prefix")
        if self.mc_letter and any(len(seq) != self.cut + 1 for seq in self.sequences):
            raise ValueError(f"{self.id} requires single-token choice letters")

    @property
    def basis_prompt(self):
        return self.sequences[0][:self.cut]

    @property
    def prompt(self):
        return self.basis_prompt

    @property
    def choice_tokens(self):
        return tuple(seq[self.cut] for seq in self.sequences) if self.mc_letter else ()


@lru_cache(maxsize=None)
def model_source(model_key, override=None):
    if override is not None:
        if not (override / "config.json").is_file():
            raise ValueError(f"Expected a local model snapshot in {override}")
        return override
    from huggingface_hub import hf_hub_download

    name, revision = MODELS[model_key]
    return Path(hf_hub_download(name, "config.json", revision=revision, local_files_only=True)).parent


@lru_cache(maxsize=None)
def dataset_snapshot(name, revision):
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(name, repo_type="dataset", revision=revision, local_files_only=True))


def parquet_rows(path, columns=None):
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(path).iter_batches(columns=columns):
        yield from batch.to_pylist()


def official_checksum(benchmark, format):
    if format == "continuation":
        return OFFICIAL[benchmark][1]
    if format == "mc_letter":
        return MC_LETTER_SHA256[benchmark]
    raise ValueError(f"Unknown official prompt format: {format}")


@lru_cache(maxsize=None)
def official_records(benchmark, format="continuation"):
    checksum = official_checksum(benchmark, format)
    name, revision, shard = OFFICIAL_SHARDS[benchmark]
    source = dataset_snapshot(name, revision) / f"{shard}-00000-of-00001.parquet"
    count = OFFICIAL[benchmark][0]
    records = []
    for row in parquet_rows(source):
        if benchmark == "hellaswag":
            qid, stem, gold, options = f"hellaswag_{row['ind']}", row["ctx"], int(row["label"]), row["endings"]
        else:
            labels = row["choices"]["label"]
            gold = labels.index(row["answerKey"])
            options = row["choices"]["text"]
            if benchmark == "arc_challenge":
                qid, stem = f"arc_{row['id']}", row["question"]
            else:
                qid, stem = f"obqa_{row['id']}", row["question_stem"]
        if format == "mc_letter":
            # ARC includes three- and five-option items. Relabel every source option in order.
            letters = ascii_uppercase[:len(options)]
            option_list = "\n".join(f"{letter}. {text}" for letter, text in zip(letters, options, strict=True))
            prompt = f"Question: {stem}\n{option_list}\nAnswer:"
            choices = tuple(f" {letter}" for letter in letters)
        else:
            prompt = f"Question: {stem}\nAnswer:" if benchmark == "arc_challenge" else stem
            choices = [" " + text for text in options]
        records.append((qid, prompt, gold, choices))
        if len(records) == count:
            break
    if len(records) != count or len({record[0] for record in records}) != count or json_digest(records) != checksum:
        raise ValueError(f"{benchmark}/{format} differs from the pinned Tier 1 items or order")
    return tuple(records)


def official_examples(tokenizer, benchmark, format="continuation"):
    mc_letter = format == "mc_letter"
    for qid, text, gold, choices in official_records(benchmark, format):
        prompt = tuple(tokenizer.encode(text, add_special_tokens=True))
        has_boundary_change = False
        sequences = []
        for choice in choices:
            ids = tuple(tokenizer.encode(text + choice, add_special_tokens=True))
            if ids[:len(prompt)] != prompt or len(ids) <= len(prompt):
                ids = prompt + tuple(tokenizer.encode(choice, add_special_tokens=False))
                has_boundary_change = True
            sequences.append(ids)
        if mc_letter and len(set(sequences)) != len(choices):
            raise ValueError(f"{qid} requires distinct single-token choice letters")
        yield DecisionExample(qid, tuple(sequences), len(prompt), gold, benchmark, mc_letter), has_boundary_change


def swag_examples(tokenizer):
    data = json.loads((ROOT / "data/swag_near_boundary_20.json").read_bytes())
    model, revision = MODELS["minicpm5_1b"]
    if (data["model_id"], data["revision"], len(data["test"])) != (model, revision, 20):
        raise ValueError("Expected the pinned SWAG 20 confirmation set")
    bos = () if tokenizer.bos_token_id is None else (tokenizer.bos_token_id,)
    for row in data["test"]:
        prompt = bos + tuple(tokenizer.encode(row["prompt"], add_special_tokens=False))
        sequences = tuple(prompt + tuple(tokenizer.encode(row[key], add_special_tokens=False))
                          for key in ("gold_cont", "wrong_cont"))
        yield DecisionExample(str(row["id"]), sequences, len(prompt), 0, "swag20")


def words(text):
    return tuple(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


class PromptExclusions:
    """Filter exact normalized benchmark stems, including inside task templates."""

    def __init__(self, prompts):
        phrases = {words(prompt) for prompt in prompts} - {()}
        self.short = {p for p in phrases if len(p) < 4}
        self.long = defaultdict(list)
        for phrase in sorted(phrases - self.short):
            self.long[phrase[:4]].append(phrase)
        self.count = len(phrases)
        self.digest = json_digest(sorted(phrases))

    def matches(self, text):
        tokens = words(text)
        if tokens in self.short:
            return True
        for line in text.splitlines():
            tokens_line = words(line)
            if tokens_line in self.short or (tokens_line[:1] == ("question",) and tokens_line[1:] in self.short):
                return True
        return any(tokens[i:i + len(phrase)] == phrase
                   for i in range(len(tokens) - 3) for phrase in self.long.get(tokens[i:i + 4], ()))


def benchmark_exclusions():
    prompts = []
    for benchmark, (name, revision, _) in OFFICIAL_SHARDS.items():
        root = dataset_snapshot(name, revision)
        if benchmark == "arc_challenge":
            globs, column = ("ARC-Challenge/*.parquet", "ARC-Easy/*.parquet"), "question"
        elif benchmark == "openbookqa":
            globs, column = ("main/*.parquet",), "question_stem"
        else:
            globs, column = ("data/*.parquet",), "ctx"
        for glob in globs:
            files = sorted(root.glob(glob))
            if not files:
                raise ValueError(f"Missing cached benchmark exclusions for {benchmark}/{glob}")
            for shard in files:
                prompts.extend(r[column] for r in parquet_rows(shard, columns=[column]))
    for path in (ROOT / "data").glob("swag_*.json"):
        data = json.loads(path.read_bytes())
        for split in ("train", "test"):
            prompts.extend(row["prompt"] for row in data[split])
    exclusions = PromptExclusions(prompts)
    if exclusions.count < MIN_PROTECTED_PROMPTS:
        raise ValueError(f"Expected at least {MIN_PROTECTED_PROMPTS} protected prompts, found {exclusions.count}")
    return exclusions


def tokenize_anchors(tokenizer, texts):
    return tuple(tuple(tokenizer.encode(t, add_special_tokens=True)) for t in texts)


def pad_token(tokenizer):
    return tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0


def _parse_bank_row(row, name, vocab_size):
    task_type, choices, id_prefix = BANKS[name]
    qid = row["id"]
    if not isinstance(qid, str):
        raise ValueError(f"Invalid ID type in {name}")
    if EXCLUDED.search(qid) or not qid.startswith(id_prefix):
        return None
    entries = row["sequences"]
    if row["task_type"] != task_type or len(entries) not in choices:
        raise ValueError(f"Unexpected contrastive schema at {qid}")
    if any(not isinstance(e, list) or len(e) != 2 or not isinstance(e[0], list)
           or type(e[1]) is not int for e in entries):
        raise ValueError(f"Expected [token_ids, cut] pairs at {qid}")
    cut = entries[0][1]
    if any(c != cut or any(type(t) is not int or not 0 <= t < vocab_size for t in ids) for ids, c in entries):
        raise ValueError(f"Unequal cuts or invalid tokenizer IDs at {qid}")
    return DecisionExample(qid, tuple(tuple(ids) for ids, _ in entries), cut, row["gold"], name, task_type == "mc_letter")


class BalancedBanks:
    """Disjoint per-bank pools and seeded, round-robin exposure."""

    def __init__(self, pools, fingerprint, audit):
        self.pools, self.fingerprint, self.audit = pools, fingerprint, audit

    def rows(self, split, count=None, order_seed=2026):
        pools = self.pools[split]
        if split != "train":
            items = tuple(row for group in zip(*pools.values(), strict=True) for row in group)
            return items if count is None else items[:count]
        if count is None or count < 1:
            raise ValueError("Specify a positive training exposure count")

        def stream(bank, pool):
            for epoch in itertools.count():
                order = list(pool)
                random.Random(f"{order_seed}:{bank}:{epoch}").shuffle(order)
                yield from order

        streams = itertools.cycle(stream(k, v) for k, v in pools.items())
        return tuple(next(next(streams)) for _ in range(count))

    def report(self, count, order_seed):
        counts = Counter(row.bank for row in self.rows("train", count, order_seed))
        ratios = {bank: {"train_draws": counts[bank], "fraction": counts[bank] / count,
                         "holdout": len(self.pools["holdout"][bank]), "tuning": len(self.pools["tune"][bank])}
                  for bank in self.pools["train"]}
        return {"sampling": ratios, "data_sha256": self.fingerprint, **self.audit}


def load_banks(bank_dir, model_dir, tokenizer, exclusions, *, train=TRAIN_PER_BANK, holdout=HOLDOUT_PER_BANK,
               tune=TUNE_PER_BANK, max_length=MAX_LENGTH, on_selected=None):
    """Select the partition and optionally expose each accepted example with its original line bytes."""
    if min(train, holdout, tune, max_length) < 1:
        raise ValueError("Bank sizes and sequence limits must be positive")
    manifest = json.loads((bank_dir.parent / "DATASET.json").read_bytes())
    hashes = {file_digest(p) for p in (bank_dir.parent / "tokenizer.json", model_dir / "tokenizer.json")}
    if manifest["format_version"] != 1 or hashes != {manifest["tokenizer_sha256"]} or hashes != {TOKENIZER_SHA}:
        raise ValueError("Contrastive banks and MiniCPM5-1B must share the pinned tokenizer SHA-256")
    vocab_size = len(tokenizer)
    pools = {"train": {}, "holdout": {}, "tune": {}}
    seen_ids, seen_prompts = set(), set()
    skipped = Counter()
    audit = hashlib.sha256()
    audit.update(exclusions.digest.encode())
    for name, (task_type, _, _) in BANKS.items():
        catalog = manifest["banks"][name]
        if catalog["task_type"] != task_type or catalog["path"] != f"banks/{name}.jsonl" or EXCLUDED.search(name):
            raise ValueError(f"Unexpected bank provenance for {name}")
        path = bank_dir / f"{name}.jsonl"
        offsets = [off for off, in struct.iter_unpack("<Q", path.with_suffix(".idx").read_bytes())]
        if (len(offsets) != catalog["rows"] or not offsets or offsets[0] != 0
                or offsets[-1] >= path.stat().st_size or any(a >= b for a, b in zip(offsets, offsets[1:]))):
            raise ValueError(f"Invalid index for {name}")
        random.Random(f"dwc-v2-split:2026:{name}").shuffle(offsets)
        eligible = []
        with path.open("rb") as f:
            for offset in offsets:
                f.seek(offset)
                raw = f.readline()
                example = _parse_bank_row(json.loads(raw), name, vocab_size)
                if example is None:
                    skipped["provenance"] += 1
                    continue
                if max(map(len, example.sequences)) > max_length:
                    skipped["length"] += 1
                    continue
                prompt_text = tokenizer.decode(example.prompt, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                if exclusions.matches(prompt_text):
                    skipped["benchmark_prompt"] += 1
                    continue
                content = words(prompt_text)
                if not content or example.id in seen_ids or content in seen_prompts:
                    skipped["duplicate_or_empty"] += 1
                    continue
                if len(set(example.sequences)) != len(example.sequences):
                    skipped["duplicate_choices"] += 1
                    continue
                seen_ids.add(example.id)
                seen_prompts.add(content)
                eligible.append(example)
                audit.update(raw)
                audit.update(repr(example.prompt).encode())
                if on_selected is not None:
                    on_selected(example, raw)
                if len(eligible) == train + holdout + tune:
                    break
        if len(eligible) != train + holdout + tune:
            raise ValueError(f"{name} has only {len(eligible)} eligible rows under the configured filters")
        pools["holdout"][name] = tuple(eligible[:holdout])
        pools["tune"][name] = tuple(eligible[holdout:holdout + tune])
        pools["train"][name] = tuple(eligible[holdout + tune:])
    audit.update(repr((train, holdout, tune, max_length, TOKENIZER_SHA)).encode())
    return BalancedBanks(pools, audit.hexdigest(), {"tokenizer_sha256": TOKENIZER_SHA,
                         "protected_prompts": exclusions.count, "skipped": dict(skipped)})

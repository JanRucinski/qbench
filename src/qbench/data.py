"""Dataset loading, label mapping, deterministic sampling and few-shot selection."""

from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Example:
    uid: str
    text: str
    label: int


def label_names(spec: dict) -> list[str]:
    """Label names shown to the model, in the order defined in the config."""
    return [str(v) for v in spec["labels"].values()]


def _raw_to_index(spec: dict) -> dict[str, int]:
    return {str(k): i for i, k in enumerate(spec["labels"].keys())}


def _read_rows(spec: dict, split: str) -> list[dict]:
    source = spec.get("source", "hf")
    if source == "hf":
        from datasets import load_dataset

        ds = load_dataset(spec["path"], spec.get("config"), split=split, revision=spec.get("revision"))
        return [dict(r) for r in ds]
    path = Path(str(spec["path"]).format(split=split))
    if source == "jsonl":
        with path.open(encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
    if source == "csv":
        with path.open(encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh, delimiter=spec.get("delimiter", ",")))
    raise ValueError(f"unknown dataset source '{source}'")


# KLEJ PolEmo is distributed pre-tokenised ("była m", "tekst ."); this undoes the
# most visible artefacts so the model sees natural Polish text.
_PUNCT_BEFORE = re.compile(r"\s+([.,!?;:%)\]}])")
_PUNCT_AFTER = re.compile(r"([(\[{])\s+")
_AGGLUTINATIVE = re.compile(r"(\w(?:ł[aoy]?|li)) (m|ś|śmy|ście|em|eś|eśmy|eście)\b")


def detokenize(text: str) -> str:
    text = _AGGLUTINATIVE.sub(r"\1\2", text)
    text = _PUNCT_BEFORE.sub(r"\1", text)
    text = _PUNCT_AFTER.sub(r"\1", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def load_split(spec: dict, split: str) -> list[Example]:
    rows = _read_rows(spec, split)
    mapping = _raw_to_index(spec)
    tf, lf = spec.get("text_field", "text"), spec.get("label_field", "label")
    out, dropped = [], Counter()
    for i, row in enumerate(rows):
        raw = str(row[lf]).strip()
        if raw not in mapping:
            dropped[raw] += 1
            continue
        text = str(row[tf]).strip()
        if spec.get("detokenize"):
            text = detokenize(text)
        out.append(Example(uid=f"{split}-{i}", text=text, label=mapping[raw]))
    if not out:
        raise ValueError(
            f"dataset '{spec['name']}' split '{split}': no rows with a known label "
            f"(seen raw labels: {dict(dropped.most_common(10))})"
        )
    if dropped:
        print(f"[data] {spec['name']}/{split}: dropped {sum(dropped.values())} rows with unmapped labels "
              f"{dict(dropped.most_common(5))}", flush=True)
    return out


def sample_eval(examples: list[Example], n: int | None, seed: int) -> list[Example]:
    """Deterministic subsample that keeps the original order (identical for every job)."""
    if not n or n >= len(examples):
        return list(examples)
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(examples)), n))
    return [examples[i] for i in idx]


def select_shots(pool: list[Example], n_shots: int, n_labels: int, seed: int,
                 exclude: set[str] | None = None) -> list[Example]:
    """Class-balanced demonstrations (round-robin over labels), in a seeded random order."""
    rng = random.Random(seed + 1)
    by_label: dict[int, list[Example]] = defaultdict(list)
    for ex in pool:
        if not exclude or ex.uid not in exclude:
            by_label[ex.label].append(ex)
    for lst in by_label.values():
        rng.shuffle(lst)
    shots, round_ = [], 0
    while len(shots) < n_shots:
        added = False
        for lab in range(n_labels):
            if len(shots) < n_shots and round_ < len(by_label[lab]):
                shots.append(by_label[lab][round_])
                added = True
        if not added:
            break
        round_ += 1
    rng.shuffle(shots)
    return shots


def truncate(text: str, max_chars: int | None) -> str:
    if not max_chars or len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    space = cut.rfind(" ")
    if space > max_chars * 0.8:
        cut = cut[:space]
    return cut.rstrip() + " […]"


def describe(spec: dict, split: str) -> dict:
    exs = load_split(spec, split)
    names = label_names(spec)
    counts = Counter(names[e.label] for e in exs)
    lengths = sorted(len(e.text) for e in exs)
    return {
        "split": split,
        "n": len(exs),
        "labels": dict(counts),
        "chars_median": lengths[len(lengths) // 2],
        "chars_max": lengths[-1],
        "example": exs[0].text[:300],
    }

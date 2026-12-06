"""Dataset preparation for Changana speech data.

Manifest format (JSON Lines), one utterance per line:

    {"audio": "clips/0001.wav", "text": "Avuxeni", "speaker": "spk01",
     "duration": 1.8, "consent": true}

Splits are made BY SPEAKER so the same voice never appears in train and test.
Only the standard library is required.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

REQUIRED = ("audio", "text", "speaker", "duration")
MIN_DUR, MAX_DUR = 0.5, 30.0


def normalize_text(text: str) -> str:
    """Unicode-normalise and tidy a transcription without altering orthography.

    Changana uses apostrophes and diacritics, so we do NOT strip them.
    """
    text = unicodedata.normalize("NFC", text)
    text = text.replace("’", "'").replace("‘", "'")
    return re.sub(r"\s+", " ", text).strip()


def validate_row(row: dict) -> list[str]:
    """Return a list of problems with a manifest row (empty list = valid)."""
    problems = [f"missing field: {k}" for k in REQUIRED if k not in row]
    if problems:
        return problems
    if not str(row["text"]).strip():
        problems.append("empty text")
    try:
        d = float(row["duration"])
        if not MIN_DUR <= d <= MAX_DUR:
            problems.append(f"duration {d}s outside [{MIN_DUR}, {MAX_DUR}]")
    except (TypeError, ValueError):
        problems.append("duration is not a number")
    if row.get("consent") is not True:
        problems.append("speaker consent not recorded (consent must be true)")
    return problems


def load_manifest(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def clean(rows: list[dict]) -> tuple[list[dict], list[tuple[int, list[str]]]]:
    good, bad = [], []
    for i, row in enumerate(rows):
        probs = validate_row(row)
        if probs:
            bad.append((i, probs))
        else:
            row = dict(row)
            row["text"] = normalize_text(row["text"])
            good.append(row)
    return good, bad


def split_by_speaker(rows, dev_frac=0.1, test_frac=0.1, seed=13):
    """Assign each speaker wholly to train/dev/test."""
    by_spk = defaultdict(list)
    for r in rows:
        by_spk[r["speaker"]].append(r)
    speakers = sorted(by_spk)
    random.Random(seed).shuffle(speakers)
    n = len(speakers)
    n_test = max(1, round(n * test_frac)) if n >= 3 else 0
    n_dev = max(1, round(n * dev_frac)) if n >= 3 else 0
    assign = {}
    for i, s in enumerate(speakers):
        assign[s] = "test" if i < n_test else "dev" if i < n_test + n_dev else "train"
    out = {"train": [], "dev": [], "test": []}
    for s, rs in by_spk.items():
        out[assign[s]].extend(rs)
    return out


def stats(rows) -> dict:
    hours = sum(float(r["duration"]) for r in rows) / 3600
    return {
        "utterances": len(rows),
        "speakers": len({r["speaker"] for r in rows}),
        "hours": round(hours, 3),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description="Validate, clean and split a Changana manifest.")
    p.add_argument("manifest", type=Path)
    p.add_argument("--out", type=Path, default=Path("data/processed"))
    p.add_argument("--seed", type=int, default=13)
    a = p.parse_args(argv)

    rows = load_manifest(a.manifest)
    good, bad = clean(rows)
    for i, probs in bad:
        print(f"[skip] row {i}: {'; '.join(probs)}")
    splits = split_by_speaker(good, seed=a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    for name, rs in splits.items():
        with open(a.out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(name, stats(rs))
    print("kept", len(good), "of", len(rows))


if __name__ == "__main__":
    main()

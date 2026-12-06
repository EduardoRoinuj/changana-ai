"""Word and character error rate (no external dependencies)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def edit_distance(ref: list, hyp: list) -> int:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def wer(reference: str, hypothesis: str) -> float:
    ref, hyp = reference.split(), hypothesis.split()
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)


def cer(reference: str, hypothesis: str) -> float:
    ref, hyp = list(reference), list(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)


def corpus_scores(pairs: list[tuple[str, str]]) -> dict:
    """Corpus-level WER/CER (total errors / total reference length)."""
    w_err = w_len = c_err = c_len = 0
    for ref, hyp in pairs:
        rw, hw = ref.split(), hyp.split()
        w_err += edit_distance(rw, hw)
        w_len += len(rw)
        c_err += edit_distance(list(ref), list(hyp))
        c_len += len(ref)
    return {
        "wer": w_err / w_len if w_len else 0.0,
        "cer": c_err / c_len if c_len else 0.0,
        "n": len(pairs),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description="Score predictions: JSONL with 'reference' and 'prediction'.")
    p.add_argument("predictions", type=Path)
    a = p.parse_args(argv)
    pairs = []
    with open(a.predictions, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                pairs.append((d["reference"], d["prediction"]))
    print(json.dumps(corpus_scores(pairs), indent=2))


if __name__ == "__main__":
    main()

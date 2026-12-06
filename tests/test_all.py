import json

from changana.asr.evaluate import cer, corpus_scores, wer
from changana.data.prepare import clean, normalize_text, split_by_speaker, validate_row
from changana.manual.build import build
from changana.tts.synthesize import NullBackend


def row(spk="a", text="Avuxeni", dur=2.0, consent=True):
    return {"audio": "x.wav", "text": text, "speaker": spk, "duration": dur, "consent": consent}


def test_normalize_keeps_apostrophe_and_collapses_space():
    assert normalize_text("  ndzi’  khensa ") == "ndzi' khensa"


def test_validate_flags_problems():
    assert validate_row(row()) == []
    assert validate_row(row(consent=False))
    assert validate_row(row(dur=0.1))
    assert validate_row(row(text="  "))
    assert validate_row({"audio": "x"})


def test_clean_drops_bad_rows():
    good, bad = clean([row(), row(consent=False)])
    assert len(good) == 1 and len(bad) == 1


def test_split_has_no_speaker_leakage():
    rows = [row(spk=f"s{i % 10}") for i in range(100)]
    sp = split_by_speaker(rows)
    sets = {k: {r["speaker"] for r in v} for k, v in sp.items()}
    assert not (sets["train"] & sets["test"])
    assert not (sets["train"] & sets["dev"])
    assert not (sets["dev"] & sets["test"])
    assert sum(len(v) for v in sp.values()) == 100


def test_wer_cer():
    assert wer("a b c", "a b c") == 0
    assert wer("a b c", "a x c") == 1 / 3
    assert cer("abc", "abd") == 1 / 3
    s = corpus_scores([("a b", "a b"), ("c d", "c x")])
    assert s["wer"] == 0.25


def test_manual_builds_without_audio(tmp_path):
    lessons = tmp_path / "lessons"
    lessons.mkdir()
    (lessons / "01.json").write_text(
        json.dumps(
            {"id": "01", "title": "T", "phrases": [{"id": "a", "changana": "Avuxeni", "portuguese": "Bom dia"}]}
        ),
        encoding="utf-8",
    )
    index = build(lessons, tmp_path / "site", NullBackend())
    text = index.read_text(encoding="utf-8")
    assert "Avuxeni" in text and "Bom dia" in text and "revisto" in text

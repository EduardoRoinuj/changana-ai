# changana-ai

Open speech technology and learning materials for **Changana (Xichangana)**, a Bantu language spoken in southern Mozambique that has almost no speech technology today.

*Ferramentas abertas de voz e materiais de aprendizagem para a língua **Changana (Xichangana)**.*

## Goals

1. **Speech-to-text (ASR):** transcribe Changana speech to text.
2. **Text-to-speech (TTS):** generate Changana voice from text.
3. **Learning manual:** a Changana course for Portuguese speakers, with audio from the TTS model and short animations.
4. **Open data:** a consented, documented speech dataset released under an open licence.

## Status

Early stage. What exists today:

| Component | State |
|---|---|
| Dataset tooling (`changana-data`): validate, normalise, split by speaker | Working, tested |
| ASR evaluation (`changana-eval`): WER and CER | Working, tested |
| Manual builder (`changana-manual`): static site with audio and video slots | Working, tested |
| ASR fine-tuning (Whisper) | Reference code, not yet run at scale |
| TTS backend interface (VITS) | Interface only; the Changana voice is not trained yet |
| Lesson content | Two sample phrases, **not yet reviewed by native speakers** |

No trained models and no dataset have been released yet. See [docs/ROADMAP.md](docs/ROADMAP.md).

## Quick start

```bash
pip install -e .[dev]
pytest

# validate and split a manifest (see docs/DATA.md for the format)
changana-data data/manifest.jsonl --out data/processed

# build the manual (no audio until a voice model exists)
changana-manual --lessons lessons --out site --tts none
```

For model training: `pip install -e .[asr]` or `.[tts]` (GPU recommended).

## Contributing

Native speakers are the most valuable contributors: recording, transcribing and reviewing lessons. Read [docs/DATA.md](docs/DATA.md) first. Every recording needs the speaker's informed consent.

## Licence

Code: Apache-2.0. Data and lesson content: to be released under CC BY-SA 4.0, only with contributor consent.

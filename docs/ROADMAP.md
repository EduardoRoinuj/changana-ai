# Roadmap

1. **Data (now):** record and transcribe a first set from several native speakers; publish a dataset card. Target: a first public release with a small, clean set.
2. **ASR baseline:** fine-tune Whisper small on the first release; report WER and CER on speaker-held-out test data with `changana-eval`.
3. **TTS baseline:** train a VITS-style model on a clean single-speaker set (with the speaker's consent); publish it in Hugging Face format so `--tts hf-vits` works.
4. **Manual v1:** 10 reviewed lessons with generated audio and short animations.
5. **Release:** models, dataset and manual under open licences, with documentation in Portuguese and English.

Targets are goals, not results. Nothing above is claimed as done until it appears in the Status table of the README.

# Data guidelines

## Manifest format

JSON Lines, one utterance per line:

```json
{"audio": "clips/0001.wav", "text": "Avuxeni", "speaker": "spk01", "duration": 1.8, "consent": true}
```

- `audio`: path relative to the data folder; mono WAV, 16 kHz or higher.
- `text`: transcription in standard Changana orthography. Do not remove apostrophes or diacritics.
- `speaker`: anonymous ID, never a real name.
- `consent`: must be `true`. Rows without recorded consent are rejected by `changana-data`.

## Consent and ethics

- Explain to each speaker how the recording will be used and released (open dataset and models).
- Record consent in writing or on audio, and keep it separate from the public data.
- Do not publish personal information. Speaker IDs are anonymous.
- Speakers can ask for their recordings to be removed.

## Quality

- Quiet room, consistent microphone, 1 to 30 seconds per clip.
- Prefer several speakers over many hours from one speaker. Splits are made by speaker, so the test set holds voices unseen in training.
- A second native speaker should review a sample of transcriptions.

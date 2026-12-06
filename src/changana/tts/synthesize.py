"""Text-to-speech backends for Changana.

A backend turns text into a WAV file. The manual builder uses this interface, so the
trained Changana voice can be plugged in without changing the rest of the project.

STATUS: `HFVitsBackend` loads any VITS-style model from the Hugging Face format
(a model you train and publish, or one that supports a related language for a baseline).
Training the Changana voice itself is documented in docs/ROADMAP.md.
"""
from __future__ import annotations

from pathlib import Path
from typing import Protocol


class TTSBackend(Protocol):
    def synthesize(self, text: str, out_path: Path) -> Path: ...


class NullBackend:
    """Writes nothing. Lets the manual build before a voice model exists."""

    def synthesize(self, text: str, out_path: Path) -> Path:
        return out_path


class HFVitsBackend:
    def __init__(self, model_id_or_path: str):
        import torch
        from transformers import AutoTokenizer, VitsModel

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_id_or_path)
        self.model = VitsModel.from_pretrained(model_id_or_path).eval()

    def synthesize(self, text: str, out_path: Path) -> Path:
        import scipy.io.wavfile as wav

        inputs = self.tokenizer(text, return_tensors="pt")
        with self.torch.no_grad():
            wave = self.model(**inputs).waveform[0].numpy()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        wav.write(out_path, self.model.config.sampling_rate, wave)
        return out_path


def get_backend(name: str, model: str | None = None) -> TTSBackend:
    if name == "none":
        return NullBackend()
    if name == "hf-vits":
        if not model:
            raise ValueError("--tts-model is required for the hf-vits backend")
        return HFVitsBackend(model)
    raise ValueError(f"unknown TTS backend: {name}")

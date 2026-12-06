"""Fine-tune Whisper for Changana speech-to-text.

STATUS: reference implementation. It has not been run at scale yet; it needs a GPU
and a prepared dataset (see `changana-data`). Install with `pip install -e .[asr]`.

Usage:
    python -m changana.asr.finetune --train data/processed/train.jsonl \
        --dev data/processed/dev.jsonl --base openai/whisper-small --out models/asr-v0
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path


def build_dataset(path: Path, processor, audio_root: Path):
    import librosa
    from datasets import Dataset

    from changana.data.prepare import load_manifest

    rows = load_manifest(path)

    def gen():
        for r in rows:
            audio, _ = librosa.load(audio_root / r["audio"], sr=16000)
            feats = processor.feature_extractor(audio, sampling_rate=16000).input_features[0]
            labels = processor.tokenizer(r["text"]).input_ids
            yield {"input_features": feats, "labels": labels}

    return Dataset.from_generator(gen)


@dataclass
class Collator:
    processor: object
    decoder_start_token_id: int

    def __call__(self, features):
        import torch

        inputs = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(inputs, return_tensors="pt")
        labels = self.processor.tokenizer.pad(
            [{"input_ids": f["labels"]} for f in features], return_tensors="pt"
        )
        ids = labels["input_ids"].masked_fill(labels["attention_mask"].eq(0), -100)
        # Drop a leading decoder-start token if the tokenizer already added it.
        if (ids[:, 0] == self.decoder_start_token_id).all():
            ids = ids[:, 1:]
        batch["labels"] = ids
        return batch


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--dev", type=Path, required=True)
    p.add_argument("--audio-root", type=Path, default=Path("data"))
    p.add_argument("--base", default="openai/whisper-small")
    p.add_argument("--out", type=Path, default=Path("models/asr-v0"))
    p.add_argument("--epochs", type=float, default=10)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--batch", type=int, default=8)
    a = p.parse_args(argv)

    from transformers import (
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        WhisperForConditionalGeneration,
        WhisperProcessor,
    )

    # Whisper has no Changana token. Closely related Bantu languages in Whisper
    # (e.g. Shona, Swahili) can be tried as the language prompt; leave unset to let
    # the fine-tuned model learn it from data.
    processor = WhisperProcessor.from_pretrained(a.base, task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(a.base)
    model.generation_config.forced_decoder_ids = None

    train = build_dataset(a.train, processor, a.audio_root)
    dev = build_dataset(a.dev, processor, a.audio_root)

    args = Seq2SeqTrainingArguments(
        output_dir=str(a.out),
        per_device_train_batch_size=a.batch,
        learning_rate=a.lr,
        num_train_epochs=a.epochs,
        eval_strategy="epoch",
        save_strategy="epoch",
        fp16=True,
        logging_steps=25,
        report_to=[],
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train,
        eval_dataset=dev,
        data_collator=Collator(processor, model.config.decoder_start_token_id),
    )
    trainer.train()
    trainer.save_model(str(a.out))
    processor.save_pretrained(str(a.out))


if __name__ == "__main__":
    main()

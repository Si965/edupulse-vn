from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.config import ARTIFACTS_DIR, ID_TO_LABEL, LABEL_TO_ID, PHOBERT_MODEL_NAME
from src.data import load_split
from src.metrics import classification_metrics
from src.text import segment_for_phobert


class SentimentDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, tokenizer, max_length: int):
        self.labels = frame["label"].tolist()
        self.encodings = tokenizer(
            [segment_for_phobert(text) for text in frame["text"]],
            truncation=True,
            max_length=max_length,
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict:
        item = {key: values[index] for key, values in self.encodings.items()}
        item["labels"] = self.labels[index]
        return item


def compute_metrics(eval_prediction) -> dict[str, float]:
    logits, labels = eval_prediction
    predictions = np.argmax(logits, axis=-1)
    return classification_metrics(labels, predictions)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune PhoBERT-base-v2 trên UIT-VSFC")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=ARTIFACTS_DIR / "phobert")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    train = load_split("train")
    dev = load_split("dev")
    test = load_split("test")

    tokenizer = AutoTokenizer.from_pretrained(PHOBERT_MODEL_NAME, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        PHOBERT_MODEL_NAME,
        num_labels=3,
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )

    train_dataset = SentimentDataset(train, tokenizer, args.max_length)
    dev_dataset = SentimentDataset(dev, tokenizer, args.max_length)
    test_dataset = SentimentDataset(test, tokenizer, args.max_length)

    has_cuda = torch.cuda.is_available()
    training_args = TrainingArguments(
        output_dir=str(args.output_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        weight_decay=0.01,
        warmup_ratio=0.1,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=100,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=2,
        fp16=has_cuda,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=dev_dataset,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    trainer.train()

    dev_metrics = trainer.evaluate(dev_dataset, metric_key_prefix="dev")
    test_output = trainer.predict(test_dataset, metric_key_prefix="test")
    test_pred = np.argmax(test_output.predictions, axis=-1)

    final_dir = args.output_dir / "model"
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics = {**dev_metrics, **test_output.metrics}
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame(
        {
            "text": test["text"],
            "label": test["label"],
            "label_name": test["label"].map(ID_TO_LABEL),
            "prediction": test_pred,
            "prediction_name": [ID_TO_LABEL[int(x)] for x in test_pred],
        }
    ).to_csv(args.output_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Saved model: {final_dir}")


if __name__ == "__main__":
    main()


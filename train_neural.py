from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from src.config import ARTIFACTS_DIR, ID_TO_LABEL
from src.data import load_split
from src.metrics import classification_metrics
from src.neural import (
    NeuralModelConfig,
    SentimentDataset,
    build_vocabulary,
    collate_batch,
    create_model,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(
    frame: pd.DataFrame,
    vocabulary: dict[str, int],
    max_length: int,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    dataset = SentimentDataset(
        frame["text"].tolist(),
        frame["label"].tolist(),
        vocabulary,
        max_length,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_batch,
        num_workers=0,
    )


def predict(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[list[int], list[list[float]]]:
    predictions: list[int] = []
    probabilities: list[list[float]] = []
    model.eval()
    with torch.inference_mode():
        for tokens, lengths, _ in loader:
            logits = model(tokens.to(device), lengths.to(device))
            batch_probabilities = torch.softmax(logits, dim=-1).cpu()
            probabilities.extend(batch_probabilities.tolist())
            predictions.extend(batch_probabilities.argmax(dim=-1).tolist())
    return predictions, probabilities


def main() -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện CNN hoặc BiLSTM cho UIT-VSFC")
    parser.add_argument("--model", choices=("cnn", "bilstm"), required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--max-vocab", type=int, default=30_000)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-dev-samples", type=int)
    parser.add_argument("--max-test-samples", type=int)
    args = parser.parse_args()

    set_seed(args.seed)
    train = load_split("train")
    dev = load_split("dev")
    test = load_split("test")
    if args.max_train_samples:
        train = train.sample(min(args.max_train_samples, len(train)), random_state=args.seed)
    if args.max_dev_samples:
        dev = dev.sample(min(args.max_dev_samples, len(dev)), random_state=args.seed)
    if args.max_test_samples:
        test = test.sample(min(args.max_test_samples, len(test)), random_state=args.seed)

    vocabulary = build_vocabulary(train["text"], max_vocab=args.max_vocab)
    train_loader = make_loader(
        train, vocabulary, args.max_length, args.batch_size, shuffle=True
    )
    dev_loader = make_loader(dev, vocabulary, args.max_length, args.batch_size, shuffle=False)
    test_loader = make_loader(test, vocabulary, args.max_length, args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = NeuralModelConfig(
        architecture=args.model,
        vocab_size=len(vocabulary),
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    )
    model = create_model(config).to(device)
    class_weights = compute_class_weight(
        class_weight="balanced", classes=np.array([0, 1, 2]), y=train["label"].to_numpy()
    )
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device)
    )
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)

    best_state = copy.deepcopy(model.state_dict())
    best_dev_metrics: dict[str, float] | None = None
    stale_epochs = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for tokens, lengths, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(tokens.to(device), lengths.to(device))
            loss = criterion(logits, labels.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(labels)

        dev_prediction, _ = predict(model, dev_loader, device)
        dev_metrics = classification_metrics(dev["label"], dev_prediction)
        print(
            f"Epoch {epoch}/{args.epochs} - loss={total_loss / len(train):.4f} "
            f"- dev_macro_f1={dev_metrics['macro_f1']:.4f}"
        )
        if best_dev_metrics is None or dev_metrics["macro_f1"] > best_dev_metrics["macro_f1"]:
            best_dev_metrics = dev_metrics
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print("Early stopping")
                break

    model.load_state_dict(best_state)
    test_prediction, test_probabilities = predict(model, test_loader, device)
    test_metrics = classification_metrics(test["label"], test_prediction)

    output_dir = args.output_dir or ARTIFACTS_DIR / args.model
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "vocabulary": vocabulary,
            "max_length": args.max_length,
            "config": config.__dict__,
        },
        output_dir / "model.pt",
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(
            {"dev": best_dev_metrics, "test": test_metrics},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    predictions = pd.DataFrame(
        {
            "text": test["text"].tolist(),
            "label": test["label"].tolist(),
            "label_name": test["label"].map(ID_TO_LABEL).tolist(),
            "prediction": test_prediction,
            "prediction_name": [ID_TO_LABEL[int(value)] for value in test_prediction],
        }
    )
    for label_id in range(3):
        predictions[f"probability_{label_id}"] = [row[label_id] for row in test_probabilities]
    predictions.to_csv(output_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")
    print(json.dumps(test_metrics, ensure_ascii=False, indent=2))
    print(f"Saved model: {output_dir / 'model.pt'}")


if __name__ == "__main__":
    main()

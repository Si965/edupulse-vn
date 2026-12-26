from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.config import ARTIFACTS_DIR, ID_TO_LABEL
from src.data import load_split
from src.metrics import classification_metrics
from src.text import normalize_text


def build_pipeline(max_features: int) -> Pipeline:
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    preprocessor=normalize_text,
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.98,
                    sublinear_tf=True,
                    max_features=max_features,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    preprocessor=normalize_text,
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=3,
                    sublinear_tf=True,
                    max_features=max_features,
                ),
            ),
        ]
    )
    classifier = CalibratedClassifierCV(
        LinearSVC(C=1.5, class_weight="balanced", random_state=42),
        cv=3,
        method="sigmoid",
    )
    return Pipeline([("tfidf", features), ("classifier", classifier)])


def main() -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện TF-IDF + Linear SVM")
    parser.add_argument("--max-features", type=int, default=50_000)
    parser.add_argument("--output-dir", type=Path, default=ARTIFACTS_DIR / "linear_svm")
    args = parser.parse_args()

    train = load_split("train")
    dev = load_split("dev")
    test = load_split("test")

    model = build_pipeline(args.max_features)
    model.fit(train["text"], train["label"])
    dev_prediction = model.predict(dev["text"])
    dev_metrics = classification_metrics(dev["label"], dev_prediction)

    train_dev = pd.concat([train, dev], ignore_index=True)
    model.fit(train_dev["text"], train_dev["label"])
    test_prediction = model.predict(test["text"])
    test_metrics = classification_metrics(test["label"], test_prediction)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output_dir / "model.joblib")
    (args.output_dir / "metrics.json").write_text(
        json.dumps({"dev": dev_metrics, "test": test_metrics}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    pd.DataFrame(
        {
            "text": test["text"],
            "label": test["label"],
            "label_name": test["label"].map(ID_TO_LABEL),
            "prediction": test_prediction,
            "prediction_name": [ID_TO_LABEL[int(value)] for value in test_prediction],
        }
    ).to_csv(args.output_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")
    print(json.dumps(test_metrics, ensure_ascii=False, indent=2))
    print(f"Saved model: {args.output_dir / 'model.joblib'}")


if __name__ == "__main__":
    main()

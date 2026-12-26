from __future__ import annotations

import argparse
import json

import joblib
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.catalog import EXTRA_MODEL_KEYS
from src.config import ARTIFACTS_DIR, ID_TO_LABEL
from src.data import load_split
from src.metrics import classification_metrics
from train_baseline import build_pipeline


def build_model(key: str) -> Pipeline:
    features = build_pipeline(50_000).named_steps["tfidf"]
    steps = [("tfidf", features)]
    if key in {"random_forest", "gradient_boosting", "mlp"}:
        steps.append(("svd", TruncatedSVD(n_components=64, random_state=42)))
    if key == "mlp":
        steps.append(("scale", StandardScaler()))
    estimators = {
        "naive_bayes": ComplementNB(alpha=0.5),
        "knn": KNeighborsClassifier(n_neighbors=11, metric="cosine", weights="distance", n_jobs=2),
        "random_forest": RandomForestClassifier(
            n_estimators=120, max_depth=20, class_weight="balanced", n_jobs=2, random_state=42
        ),
        "gradient_boosting": HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=15, learning_rate=0.1,
            class_weight="balanced", early_stopping=False, random_state=42
        ),
        "mlp": MLPClassifier(
            hidden_layer_sizes=(64,), max_iter=100, alpha=0.001, random_state=42
        ),
    }
    return Pipeline([*steps, ("classifier", estimators[key])])


def main() -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện năm mô hình mở rộng UIT-VSFC")
    parser.add_argument("--model", choices=EXTRA_MODEL_KEYS, action="append")
    args = parser.parse_args()
    train, dev, test = (load_split(split) for split in ("train", "dev", "test"))
    train_dev = pd.concat([train, dev], ignore_index=True)
    output_columns = test.assign(label_name=test["label"].map(ID_TO_LABEL))
    with threadpool_limits(limits=2):
        for key in args.model or EXTRA_MODEL_KEYS:
            print(f"Training {key}", flush=True)
            model = build_model(key)
            model.fit(train["text"], train["label"])
            dev_metrics = classification_metrics(dev["label"], model.predict(dev["text"]))
            model.fit(train_dev["text"], train_dev["label"])
            predicted = model.predict(test["text"])
            test_metrics = classification_metrics(test["label"], predicted)
            output = ARTIFACTS_DIR / key
            output.mkdir(parents=True, exist_ok=True)
            joblib.dump(model, output / "model.joblib")
            (output / "metrics.json").write_text(
                json.dumps({"dev": dev_metrics, "test": test_metrics}, indent=2), encoding="utf-8"
            )
            predictions = output_columns.assign(
                prediction=predicted, prediction_name=[ID_TO_LABEL[int(item)] for item in predicted]
            )
            predictions.to_csv(output / "test_predictions.csv", index=False, encoding="utf-8-sig")
            print(f"{key}: {test_metrics}", flush=True)


if __name__ == "__main__":
    main()

"""Verify saved test metrics and exercise the dashboard with all trained models."""
import json
from math import isclose
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.catalog import MODEL_LABELS
from src.config import ARTIFACTS_DIR
from src.data import load_split
from src.metrics import classification_metrics


def main():
    expected = load_split("test")
    assert len(MODEL_LABELS) == 10
    for key in MODEL_LABELS:
        folder = ARTIFACTS_DIR / key
        predictions = pd.read_csv(folder / "test_predictions.csv", keep_default_na=False)
        assert predictions["text"].equals(expected["text"]), key
        assert predictions["label"].equals(expected["label"]), key
        assert set(predictions["prediction"]) <= {0, 1, 2}, key
        saved = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        saved = saved.get("test", saved)
        actual = classification_metrics(predictions["label"], predictions["prediction"])
        assert all(isclose(value, saved[metric], abs_tol=1e-10) for metric, value in actual.items()), key
    print("Verified 10 models × 5 metrics over 3,166 test examples", flush=True)

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=120).run()
    assert not app.exception, app.exception
    assert len(app.multiselect[0].options) == 10
    benchmark = next(item.value for item in app.dataframe if "Macro F1" in item.value)
    assert benchmark.shape == (10, 5)

    def click(label):
        next(button for button in app.button if button.label == label).click().run()
        assert not app.exception, app.exception

    click("Phân tích cảm xúc")
    assert any("nhập phản hồi" in item.value for item in app.warning)
    app.text_area[0].set_value("Giảng viên giảng rất dễ hiểu và luôn giúp sinh viên.")
    app.multiselect[0].set_value([])
    click("Phân tích cảm xúc")
    assert any("chọn ít nhất" in item.value for item in app.warning)
    app.multiselect[0].set_value(list(MODEL_LABELS.values()))
    click("Phân tích cảm xúc")
    assert not app.error, app.error
    results = next(item.value for item in app.dataframe if "Dự đoán" in item.value)
    assert results.shape == (10, 4)
    probabilities = results.drop(columns="Dự đoán")
    assert probabilities.apply(lambda column: column.between(0, 1).all()).all()
    assert all(isclose(total, 1, abs_tol=1e-6) for total in probabilities.sum(axis=1))
    print("Verified one submission with 10 real models and 30 probabilities", flush=True)

    app.radio(key="split_filter").set_value("Test")
    app.radio(key="sentiment_filter").set_value("Trung tính")
    app.run()
    quote = next(button for button in app.button if button.label == "Đưa vào trình phân tích")
    assert quote.key.startswith("quote_Test_")
    quote.click().run()
    assert app.text_area[0].value in set(expected.loc[expected["label"] == 1, "text"])
    click("Đặt lại bộ lọc")
    assert app.radio(key="split_filter").value == "Tất cả"
    assert app.radio(key="sentiment_filter").value == "Tất cả"
    print("Verified input validation, filters, reset and quote transfer", flush=True)


if __name__ == "__main__":
    main()

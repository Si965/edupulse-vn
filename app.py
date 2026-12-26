from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.catalog import MODEL_LABELS
from src.config import ARTIFACTS_DIR, DATA_DIR, ID_TO_LABEL
from src.data import load_split
from src.text import normalize_text, segment_for_phobert


st.set_page_config(
    page_title="Phân tích cảm xúc tiếng Việt",
    page_icon="💬",
    layout="wide",
)

METRIC_LABELS = {
    "accuracy": "Accuracy",
    "macro_precision": "Macro Precision",
    "macro_recall": "Macro Recall",
    "macro_f1": "Macro F1",
    "weighted_f1": "Weighted F1",
}


@st.cache_resource
def load_joblib_model(path: Path):
    return joblib.load(path)


@st.cache_resource
def load_neural_model(path: Path):
    import torch

    from src.neural import load_neural_artifact

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vocabulary, max_length, _ = load_neural_artifact(path, device)
    return model, vocabulary, max_length, device


@st.cache_resource
def load_phobert(path: Path):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    return tokenizer, model, device


@st.cache_data
def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def load_predictions(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)




def predict_sklearn(text: str, model_key: str) -> tuple[int, list[float]]:
    model_path = ARTIFACTS_DIR / model_key / "model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Thiếu tệp mô hình {MODEL_LABELS[model_key]}")
    model = load_joblib_model(model_path)
    probabilities = model.predict_proba([text])[0]
    classes = [int(value) for value in model.classes_]
    ordered = [float(probabilities[classes.index(idx)]) for idx in range(3)]
    return int(max(range(3), key=ordered.__getitem__)), ordered


def predict_neural(text: str, model_key: str) -> tuple[int, list[float]]:
    import torch

    from src.neural import encode_text

    model_path = ARTIFACTS_DIR / model_key / "model.pt"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Chưa có mô hình {MODEL_LABELS[model_key]}. "
            f"Hãy chạy: python train_neural.py --model {model_key}"
        )
    model, vocabulary, max_length, device = load_neural_model(model_path)
    sequence = encode_text(text, vocabulary, max_length)
    tokens = torch.tensor([sequence], dtype=torch.long, device=device)
    lengths = torch.tensor([len(sequence)], dtype=torch.long, device=device)
    with torch.inference_mode():
        probabilities = torch.softmax(model(tokens, lengths), dim=-1)[0].cpu().tolist()
    prediction = int(max(range(3), key=probabilities.__getitem__))
    return prediction, [float(value) for value in probabilities]


def predict_phobert(text: str) -> tuple[int, list[float]]:
    import torch

    model_dir = ARTIFACTS_DIR / "phobert" / "model"
    if not model_dir.exists():
        raise FileNotFoundError("Chưa có mô hình PhoBERT. Hãy chạy: python train_phobert.py")
    tokenizer, model, device = load_phobert(model_dir)
    encoded = tokenizer(
        segment_for_phobert(text),
        return_tensors="pt",
        truncation=True,
        max_length=128,
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.inference_mode():
        probabilities = torch.softmax(model(**encoded).logits, dim=-1)[0].cpu().tolist()
    prediction = int(max(range(3), key=probabilities.__getitem__))
    return prediction, [float(value) for value in probabilities]




def available_models() -> list[str]:
    models = []
    for model_key, model_name in MODEL_LABELS.items():
        if model_key in {"cnn", "bilstm"}:
            ready = (ARTIFACTS_DIR / model_key / "model.pt").exists()
        elif model_key == "phobert":
            folder = ARTIFACTS_DIR / "phobert" / "model"
            ready = (folder / "config.json").is_file() and any(
                (folder / name).is_file() for name in ("model.safetensors", "pytorch_model.bin")
            )
        else:
            ready = (ARTIFACTS_DIR / model_key / "model.joblib").is_file()
        if ready:
            models.append(model_name)
    return models


def model_key_from_label(model_name: str) -> str:
    return next(key for key, label in MODEL_LABELS.items() if label == model_name)


def read_test_metrics(model_key: str) -> dict[str, float] | None:
    path = ARTIFACTS_DIR / model_key / "metrics.json"
    if not path.exists():
        return None
    metrics = load_json(path)
    return metrics.get("test", metrics)


def render_prediction_page() -> None:
    st.subheader("Kiểm thử phản hồi trực tiếp")
    models = available_models()
    if not models:
        st.error("Chưa có mô hình đã huấn luyện.")
        return

    examples = {
        "Tích cực": "Giảng viên rất nhiệt tình và giảng bài dễ hiểu.",
        "Trung tính": "Môn học được tổ chức vào sáng thứ hai.",
        "Tiêu cực": "Phòng học nóng và thiết bị thường xuyên bị hỏng.",
        "Nhiều ý kiến": "Thầy giảng dễ hiểu nhưng máy chiếu thường xuyên bị hỏng.",
    }
    defaults = [MODEL_LABELS[key] for key in ("baseline", "phobert") if MODEL_LABELS[key] in models]
    form_col, result_col = st.columns([5, 4], gap="large")
    with form_col:
        with st.container(border=True):
            for column, (label, sample) in zip(st.columns(len(examples)), examples.items()):
                column.button(label, on_click=set_feedback, args=(sample,), key=f"sample_{label}")
            feedback = st.text_area("Nội dung phản hồi", height=140, key="feedback_text")
            selected = st.multiselect("Mô hình dùng để phân tích", models, default=defaults)
            run = st.button("Phân tích cảm xúc", type="primary", width="stretch")

    with result_col:
        with st.container(border=True):
            st.markdown("#### Kết quả nhận diện")
            request = (feedback.strip(), tuple(selected))
            if run:
                st.session_state.pop("prediction_result", None)
                if not feedback.strip():
                    st.warning("Hãy nhập phản hồi cần phân tích.")
                elif not selected:
                    st.warning("Hãy chọn ít nhất một mô hình.")
                else:
                    rows, errors = [], []
                    with st.spinner("Đang phân tích bằng các mô hình đã chọn…"):
                        for name in selected:
                            key = model_key_from_label(name)
                            try:
                                predicted, probabilities = predict_feedback(feedback.strip(), key)
                                rows.append({
                                    "Mô hình": name, "Dự đoán": ID_TO_LABEL[predicted],
                                    **{ID_TO_LABEL[index]: value for index, value in enumerate(probabilities)},
                                })
                            except Exception as error:
                                errors.append(f"{name}: {error}")
                    st.session_state["prediction_result"] = (request, rows, errors)

            saved = st.session_state.get("prediction_result")
            if saved and saved[0] == request:
                _, rows, errors = saved
                for error in errors:
                    st.error(error)
                if rows:
                    scores = pd.DataFrame(rows).set_index("Mô hình")
                    formats = {label: "{:.2%}" for label in ID_TO_LABEL.values()}
                    st.dataframe(scores.style.format(formats), width="stretch")
                    st.caption("Các cột cảm xúc là xác suất do từng mô hình trả về.")
            elif not run:
                st.caption("Chọn các mô hình và bấm Phân tích để đối chiếu kết quả.")


def set_feedback(text: str) -> None:
    st.session_state["feedback_text"] = text


def predict_feedback(text: str, key: str) -> tuple[int, list[float]]:
    if key == "phobert":
        return predict_phobert(text)
    if key in {"cnn", "bilstm"}:
        return predict_neural(text, key)
    return predict_sklearn(text, key)


def render_comparison_page() -> None:
    st.subheader("So sánh kết quả các mô hình")
    metric_rows = []
    for model_key, model_name in MODEL_LABELS.items():
        metrics = read_test_metrics(model_key)
        if metrics:
            metric_rows.append(
                {
                    "Mô hình": model_name,
                    **{METRIC_LABELS[key]: metrics[key] for key in METRIC_LABELS},
                }
            )
    if len(metric_rows) < 2:
        st.warning("Cần kết quả của ít nhất hai mô hình để so sánh.")
        return

    comparison = pd.DataFrame(metric_rows).set_index("Mô hình")
    best_accuracy = comparison["Accuracy"].idxmax()
    best_macro_f1 = comparison["Macro F1"].idxmax()
    best_weighted_f1 = comparison["Weighted F1"].idxmax()
    columns = st.columns(3)
    columns[0].metric(
        "Accuracy tốt nhất",
        f"{comparison.loc[best_accuracy, 'Accuracy']:.2%}",
        best_accuracy,
    )
    columns[1].metric(
        "Macro F1 tốt nhất",
        f"{comparison.loc[best_macro_f1, 'Macro F1']:.2%}",
        best_macro_f1,
    )
    columns[2].metric(
        "Weighted F1 tốt nhất",
        f"{comparison.loc[best_weighted_f1, 'Weighted F1']:.2%}",
        best_weighted_f1,
    )

    st.markdown("#### Năm độ đo trên tập test")
    comparison = comparison.sort_values("Macro F1", ascending=False)
    st.dataframe(comparison.style.format("{:.2%}"), width="stretch", height=392)
    metric_name = st.selectbox(
        "Độ đo trên biểu đồ", list(METRIC_LABELS.values()), index=3
    )
    chart_data = comparison[[metric_name]].reset_index()
    chart = alt.Chart(chart_data).mark_bar(color="#1F5E3B").encode(
        y=alt.Y("Mô hình:N", sort="-x", title=None),
        x=alt.X(f"{metric_name}:Q", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%")),
        tooltip=[alt.Tooltip("Mô hình:N"), alt.Tooltip(f"{metric_name}:Q", format=".2%")],
    )
    st.altair_chart(chart, width="stretch")

    st.markdown("#### Ma trận nhầm lẫn")
    available_predictions = []
    for model_key, model_name in MODEL_LABELS.items():
        prediction_path = ARTIFACTS_DIR / model_key / "test_predictions.csv"
        if prediction_path.exists():
            available_predictions.append((model_key, model_name, prediction_path))
    if not available_predictions:
        st.info("Chưa có tệp dự đoán test để tính ma trận.")
        return
    report_model_name = st.selectbox(
        "Chọn mô hình để xem chi tiết",
        [item[1] for item in available_predictions],
        key="class_report_model",
    )
    report_path = next(
        item[2] for item in available_predictions if item[1] == report_model_name
    )
    report_predictions = load_predictions(report_path)
    matrix = confusion_matrix(
        report_predictions["label"], report_predictions["prediction"], labels=[0, 1, 2]
    )
    matrix_frame = pd.DataFrame(
        matrix,
        index=[f"Thật · {label}" for label in ID_TO_LABEL.values()],
        columns=[f"Dự đoán · {label}" for label in ID_TO_LABEL.values()],
    )
    st.dataframe(matrix_frame, width="stretch")
    st.markdown("#### Kết quả theo từng lớp")
    precision, recall, f1, support = precision_recall_fscore_support(
        report_predictions["label"],
        report_predictions["prediction"],
        labels=[0, 1, 2],
        zero_division=0,
    )
    class_report = pd.DataFrame(
        {
            "Cảm xúc": [ID_TO_LABEL[idx] for idx in range(3)],
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "Số mẫu": support,
        }
    ).set_index("Cảm xúc")
    st.dataframe(
        class_report.style.format(
            {
                "Precision": "{:.2%}",
                "Recall": "{:.2%}",
                "F1": "{:.2%}",
                "Số mẫu": "{:.0f}",
            }
        ),
        width="stretch",
    )


TOPIC_LABELS = {0: "Giảng viên", 1: "Chương trình đào tạo", 2: "Cơ sở vật chất", 3: "Khác"}
SENTIMENT_ORDER = [ID_TO_LABEL[index] for index in (2, 1, 0)]
SENTIMENT_COLORS = ["#1F5E3B", "#9B620D", "#BA3030"]


@st.cache_data
def load_feedback_dataset() -> pd.DataFrame:
    parts = []
    for split in ("train", "dev", "test"):
        frame = load_split(split)
        topics = (DATA_DIR / split / "topics.txt").read_text(encoding="utf-8-sig").splitlines()
        if len(topics) != len(frame):
            raise ValueError(f"Số nhãn chủ đề không khớp với tập {split}.")
        frame["Chủ đề"] = [TOPIC_LABELS[int(value)] for value in topics]
        frame["Tập"] = split.capitalize()
        frame["Dòng"] = frame.index + 1
        frame["Cảm xúc"] = frame["label"].map(ID_TO_LABEL)
        frame["Số token"] = frame["text"].str.split().str.len()
        frame["Chuẩn hóa"] = frame["text"].map(normalize_text)
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def render_dataset_page() -> None:
    try:
        data = load_feedback_dataset()
    except FileNotFoundError:
        st.info("Chưa có bộ dữ liệu UIT-VSFC. Xem phần chuẩn bị dữ liệu trong README.")
        return
    except ValueError as error:
        st.error(f"Không thể đọc dữ liệu UIT-VSFC: {error}")
        return
    selected_split = st.sidebar.radio("Tập dữ liệu", ["Tất cả", "Train", "Dev", "Test"], key="split_filter")
    selected_topic = st.sidebar.selectbox("Chủ đề", ["Tất cả", *TOPIC_LABELS.values()], key="topic_filter")
    sentiment = st.sidebar.radio("Nhãn cảm xúc", ["Tất cả", *SENTIMENT_ORDER], key="sentiment_filter")
    st.sidebar.button("Đặt lại bộ lọc", on_click=reset_data_filters)

    filtered = data
    for column, value in (("Tập", selected_split), ("Chủ đề", selected_topic)):
        if value != "Tất cả":
            filtered = filtered[filtered[column] == value]

    st.subheader("Tổng quan phản hồi UIT-VSFC")
    st.caption("Thống kê theo tập và chủ đề. Bộ lọc cảm xúc áp dụng cho danh sách phản hồi bên dưới.")
    for column, label in zip(st.columns(3), SENTIMENT_ORDER):
        count = int(filtered["Cảm xúc"].eq(label).sum())
        with column:
            with st.container(border=True):
                st.metric(label, f"{count / len(filtered):.1%}" if len(filtered) else "—")
                st.caption(f"{count:,} phản hồi".replace(",", "."))

    with st.container(border=True):
        st.markdown("#### Cảm xúc theo chủ đề")
        topic_counts = (
            filtered.groupby(["Chủ đề", "Cảm xúc"], sort=False)
            .size().reset_index(name="Số phản hồi")
        )
        bars = alt.Chart(topic_counts).mark_bar(cornerRadiusEnd=3).encode(
            y=alt.Y("Chủ đề:N", sort=list(TOPIC_LABELS.values()), title=None),
            x=alt.X("Số phản hồi:Q", stack="normalize", axis=alt.Axis(format="%"), title="Tỷ lệ trong chủ đề"),
            color=alt.Color(
                "Cảm xúc:N", sort=SENTIMENT_ORDER,
                scale=alt.Scale(domain=SENTIMENT_ORDER, range=SENTIMENT_COLORS),
            ),
            tooltip=["Chủ đề", "Cảm xúc", "Số phản hồi"],
        )
        st.altair_chart(bars, width="stretch")

    with st.expander("Phân bố theo tập, độ dài và chất lượng dữ liệu", expanded=True):
        split_table = pd.crosstab(data["Tập"], data["Cảm xúc"]).reindex(
            index=["Train", "Dev", "Test"], columns=SENTIMENT_ORDER, fill_value=0
        )
        percentages = split_table.div(split_table.sum(axis=1), axis=0)
        st.markdown("##### Số lượng và tỷ lệ nhãn theo tập")
        summary = split_table.copy().astype(str)
        for label in SENTIMENT_ORDER:
            summary[label] += percentages[label].map(lambda value: f" ({value:.2%})")
        summary["Tổng"] = split_table.sum(axis=1)
        st.dataframe(summary, width="stretch")
        st.caption("Tỷ lệ trung tính trong Train thấp hơn hai lớp còn lại, vì vậy bảng so sánh dùng Macro F1 để xếp hạng.")
        lengths = data.groupby("Cảm xúc")["Số token"]
        length_table = lengths.agg(["min", "median", "max"]).rename(
            columns={"min": "Ngắn nhất", "median": "Trung vị", "max": "Dài nhất"}
        )
        length_table["P95"] = lengths.quantile(0.95)
        st.dataframe(length_table.reindex(SENTIMENT_ORDER).style.format("{:.1f}"), width="stretch")
        st.caption("Độ dài được đếm theo khoảng trắng.")
        bucket_labels = ["1–5", "6–15", "16–30", "31–60", "Trên 60"]
        lengths_by_split = data.assign(
            **{"Khoảng độ dài": pd.cut(data["Số token"], [0, 5, 15, 30, 60, float("inf")],
                                       labels=bucket_labels)}
        )
        counts = pd.crosstab(lengths_by_split["Khoảng độ dài"], lengths_by_split["Tập"])
        st.markdown("##### Phân bố độ dài phản hồi")
        st.dataframe(counts.reindex(index=bucket_labels, columns=["Train", "Dev", "Test"]), width="stretch")
        grouped = data.groupby("Chuẩn hóa")
        cross_split = grouped["Tập"].nunique().gt(1).sum()
        conflicting = grouped["label"].nunique().gt(1).sum()
        duplicates = data.duplicated(["Tập", "Chuẩn hóa"]).sum()
        for column, (label, value) in zip(st.columns(3), [
            ("Dòng trùng trong cùng tập", duplicates),
            ("Câu trùng giữa các tập", cross_split),
            ("Nhóm câu có nhãn mâu thuẫn", conflicting),
        ]):
            column.metric(label, int(value))

    st.markdown("#### Trích dẫn phản hồi")
    query = st.text_input("Tìm theo nội dung", placeholder="Ví dụ: giảng bài")
    matches = filtered
    if sentiment != "Tất cả":
        matches = matches[matches["Cảm xúc"] == sentiment]
    if query.strip():
        matches = matches[matches["Chuẩn hóa"].str.contains(normalize_text(query), regex=False)]
    st.caption(f"Hiển thị tối đa 6 trong {len(matches):,} phản hồi phù hợp.".replace(",", "."))
    for row in matches.head(6).to_dict("records"):
        with st.container(border=True):
            st.caption(f"{row['Tập']} · Dòng {row['Dòng']} · {row['Chủ đề']} · {row['Cảm xúc']}")
            st.text(row["text"])
            st.button("Đưa vào trình phân tích", key=f"quote_{row['Tập']}_{row['Dòng']}",
                      on_click=set_feedback, args=(row["text"],))


def reset_data_filters() -> None:
    for key in ("split_filter", "topic_filter", "sentiment_filter"):
        st.session_state[key] = "Tất cả"


def main() -> None:
    st.sidebar.title("EduPulse VN")
    st.sidebar.caption("Phản hồi sinh viên · UIT-VSFC")
    st.title("Phân tích cảm xúc phản hồi sinh viên")
    st.caption(f"UIT-VSFC · {len(available_models())}/{len(MODEL_LABELS)} mô hình sẵn sàng")
    dataset_tab, prediction_tab, comparison_tab = st.tabs(
        ["Tổng quan dữ liệu", "Kiểm thử trực tiếp", "So sánh mô hình"]
    )
    with dataset_tab:
        render_dataset_page()
    with prediction_tab:
        render_prediction_page()
    with comparison_tab:
        render_comparison_page()


if __name__ == "__main__":
    main()


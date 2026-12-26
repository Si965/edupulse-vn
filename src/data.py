from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import DATA_DIR


SPLIT_ALIASES = {"validation": "dev", "val": "dev"}


def _read_lines(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu: {path}")
    return path.read_text(encoding="utf-8-sig").splitlines()


def load_split(split: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load one official UIT-VSFC split and validate aligned row counts."""
    split = SPLIT_ALIASES.get(split.lower(), split.lower())
    if split not in {"train", "dev", "test"}:
        raise ValueError("split phải là train, dev/validation hoặc test")

    split_dir = Path(data_dir) / split
    texts = _read_lines(split_dir / "sents.txt")
    labels = _read_lines(split_dir / "sentiments.txt")

    if len(texts) != len(labels):
        raise ValueError(
            f"Số câu ({len(texts)}) và số nhãn ({len(labels)}) không khớp ở {split}."
        )

    frame = pd.DataFrame({"text": texts, "label": labels})
    frame["text"] = frame["text"].astype(str).str.strip()
    frame["label"] = pd.to_numeric(frame["label"], errors="raise").astype(int)

    invalid_labels = sorted(set(frame["label"]) - {0, 1, 2})
    if invalid_labels:
        raise ValueError(f"Nhãn không hợp lệ trong {split}: {invalid_labels}")
    if frame["text"].eq("").any():
        raise ValueError(f"Có câu rỗng trong tập {split}.")
    return frame


def load_all_splits(data_dir: Path = DATA_DIR) -> dict[str, pd.DataFrame]:
    return {name: load_split(name, data_dir) for name in ("train", "dev", "test")}


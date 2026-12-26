import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("EDUPULSE_DATA_DIR", PROJECT_ROOT / "data" / "UIT-VSFC")).resolve()
ARTIFACTS_DIR = Path(os.environ.get("EDUPULSE_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts")).resolve()

PHOBERT_MODEL_NAME = "vinai/phobert-base-v2"

ID_TO_LABEL = {
    0: "Tiêu cực",
    1: "Trung tính",
    2: "Tích cực",
}
LABEL_TO_ID = {label: idx for idx, label in ID_TO_LABEL.items()}


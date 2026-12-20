"""
IoT Sentinel | Developed by Ibtehaj Ali Mirza

Central configuration for the whole project: paths, dataset handling,
model hyper-parameters, severity rules and upload-security limits.
Everything that a user might reasonably want to tune lives here.
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------
# Ownership / branding (kept consistent across the project)
# --------------------------------------------------------------------------
OWNER_ID = "IoT Sentinel | Developed by Ibtehaj Ali Mirza"
AUTHOR = "Ibtehaj Ali Mirza"
APP_NAME = "IoT Sentinel"
APP_SUBTITLE = (
    "An Intelligent and Explainable AI-Based Network Intrusion Detection "
    "and Attack Classification System"
)
APP_DESCRIPTION = "AI-Based Network Intrusion Detection System"
APP_VERSION = "1.0.0"
# Course project details (shown on the About page; edit to match your group).
COURSE_INFO = {
    "university": "Air University, Kharian Campus",
    "department": "Department of Computer Science",
    "course": "Artificial Intelligence Lab",
    "term": "Fall 2026",
    "instructor": "Amna Shahnawaz",
}
# One group has 2-3 students. Add every member as {"name": ..., "roll_no": ...}.
GROUP_MEMBERS = [
    {"name": "Ibtehaj Ali Mirza", "roll_no": ""},
]
DATASET_NAME = "CICIoT2023 - IoT Network Intrusion Detection Dataset"
DATASET_URL = "https://www.unb.ca/cic/datasets/iotdataset-2023.html"

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
import os

BASE_DIR = Path(__file__).resolve().parent.parent
# Optional: keep dataset/models/reports elsewhere (e.g. an external drive) by setting
# IOT_SENTINEL_HOME to a folder that contains dataset/, models/ and reports/.
_DATA_HOME = Path(os.environ["IOT_SENTINEL_HOME"]) if os.environ.get("IOT_SENTINEL_HOME") else BASE_DIR
DATASET_DIR = _DATA_HOME / "dataset"
MODELS_DIR = _DATA_HOME / "models"
REPORTS_DIR = _DATA_HOME / "reports"

# --------------------------------------------------------------------------
# Dataset handling
# --------------------------------------------------------------------------
# Name of the target column. None => auto-detect (see data_loader.detect_label_column).
LABEL_COLUMN: str | None = None
# Matched case-insensitively and ignoring spaces, underscores and hyphens ("Attack Type" == "attack_type").
LABEL_CANDIDATES = ["label", "class", "attack_cat", "attack_type", "attack", "attack_label", "category",
                    "traffic_type", "target", "output"]

# Benign label spelling in CICIoT2023 is "BenignTraffic"; matching is case-insensitive.
BENIGN_KEYWORDS = ["benign", "normal"]

# Columns that identify a flow rather than describe its behaviour. Removed if present.
IDENTIFIER_COLUMNS = [
    "flow_id", "Flow ID", "id", "Unnamed: 0", "Src IP", "Dst IP", "Source IP",
    "Destination IP", "Src Port", "Dst Port", "Timestamp", "timestamp",
]

CHUNK_SIZE = 200_000            # rows read per chunk (keeps memory bounded)
QUICK_MODE_ROWS = 100_000       # approx. rows kept in Quick Mode
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Rare classes are kept whole in Quick Mode so they are not sampled out of existence.
QUICK_MODE_MIN_PER_CLASS = 500

# --------------------------------------------------------------------------
# Models (hyper-parameters)
# --------------------------------------------------------------------------
MODEL_KEYS = ["random_forest", "decision_tree", "knn"]
MODEL_NAMES = {
    "random_forest": "Random Forest",
    "decision_tree": "Decision Tree",
    "knn": "K-Nearest Neighbors",
}
RANDOM_FOREST_PARAMS = dict(
    n_estimators=100, max_depth=None, min_samples_leaf=1,
    class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE,
)
DECISION_TREE_PARAMS = dict(
    criterion="gini", max_depth=20, min_samples_leaf=2,
    class_weight="balanced", random_state=RANDOM_STATE,
)
KNN_PARAMS = dict(n_neighbors=5, weights="distance", n_jobs=-1)

# KNN prediction cost grows with the training set, so it is capped (training rows only).
KNN_MAX_TRAIN_ROWS = 200_000

# Metric used to pick the "best" model. Macro-F1 punishes ignoring minority attacks.
BEST_MODEL_METRIC = "f1_macro"

# Optional group/time-aware style evaluation: hold out an entire attack family
# (see feature_engineering.attack_category) and measure how it is handled.
RUN_GENERALISATION_CHECK = True

# --------------------------------------------------------------------------
# Threat assessment (configurable, documented in threat_assessment.py)
# --------------------------------------------------------------------------
CATEGORY_SEVERITY = {
    "Benign": "Low",
    "DDoS": "Critical",
    "DoS": "Critical",
    "Mirai": "Critical",
    "Brute Force": "High",
    "Web-based": "High",
    "Spoofing": "High",
    "Reconnaissance": "Medium",
    "Other Attack": "High",
}
# If the model's confidence in a malicious call is below this, severity is
# capped at "Medium" and the record is flagged for manual review.
LOW_CONFIDENCE_THRESHOLD = 0.60

# --------------------------------------------------------------------------
# Upload security
# --------------------------------------------------------------------------
MAX_UPLOAD_MB = 200
MAX_UPLOAD_ROWS = 2_000_000
ALLOWED_UPLOAD_EXTENSIONS = [".csv"]

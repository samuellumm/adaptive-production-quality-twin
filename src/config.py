from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

CSV_PATH = DATA_DIR / "production_data.csv"
DATABASE_PATH = DATA_DIR / "production_quality.db"
MODEL_PATH = MODELS_DIR / "quality_model.pkl"
METRICS_PATH = MODELS_DIR / "model_metrics.json"
FEATURE_IMPORTANCE_PATH = MODELS_DIR / "feature_importance.csv"

DATABASE_URL = f"sqlite:///{DATABASE_PATH}"

RANDOM_STATE = 42

NUMERIC_FEATURES = [
    "spindle_speed_rpm",
    "feed_rate_mm_min",
    "cutting_depth_mm",
    "coolant_flow_l_min",
    "tool_wear_percent",
    "vibration_mm_s",
    "spindle_load_percent",
    "temperature_c",
]

CATEGORICAL_FEATURES = [
    "machine_id",
    "material",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

TARGET_COLUMN = "defect"


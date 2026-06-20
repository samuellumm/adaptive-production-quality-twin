import joblib
import pandas as pd

from src.config import FEATURE_COLUMNS, MODEL_PATH


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run: python -m src.model_training"
        )

    return joblib.load(MODEL_PATH)


def classify_quality_risk(defect_probability: float) -> str:
    if defect_probability < 0.25:
        return "Good"
    if defect_probability < 0.55:
        return "Warning"
    return "Critical"


def predict_quality(input_data: dict) -> dict:
    model = load_model()

    input_df = pd.DataFrame([input_data])
    input_df = input_df[FEATURE_COLUMNS]

    defect_probability = float(model.predict_proba(input_df)[0][1])
    prediction = int(defect_probability >= 0.5)
    risk_class = classify_quality_risk(defect_probability)

    return {
        "defect_probability": round(defect_probability, 4),
        "prediction": prediction,
        "risk_class": risk_class,
    }
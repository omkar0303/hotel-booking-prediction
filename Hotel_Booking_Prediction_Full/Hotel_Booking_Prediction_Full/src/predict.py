from pathlib import Path
from typing import Any

import joblib
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT_DIR / "models" / "hotel_booking_model.pkl"


def load_model() -> dict[str, Any]:
    if not MODEL_PATH.exists():
        from train_model import train

        train()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}.")

    return joblib.load(MODEL_PATH)


def predict_booking(input_data: dict[str, Any]) -> dict[str, Any]:
    model_bundle = load_model()
    feature_columns = model_bundle["feature_columns"]
    pipeline = model_bundle["pipeline"]

    booking = pd.DataFrame([input_data], columns=feature_columns)
    prediction = int(pipeline.predict(booking)[0])

    probability = None
    if hasattr(pipeline, "predict_proba"):
        probability = float(pipeline.predict_proba(booking)[0][1])

    return {
        "prediction": prediction,
        "label": "Canceled" if prediction == 1 else "Not canceled",
        "cancel_probability": probability,
    }


if __name__ == "__main__":
    sample_booking = {
        "hotel": "City Hotel",
        "lead_time": 120,
        "arrival_date_month": "July",
        "stays_in_weekend_nights": 1,
        "stays_in_week_nights": 3,
        "adults": 2,
        "children": 0,
        "babies": 0,
        "meal": "BB",
        "market_segment": "Online TA",
        "distribution_channel": "TA/TO",
        "reserved_room_type": "A",
        "deposit_type": "No Deposit",
        "customer_type": "Transient",
        "adr": 110.0,
        "required_car_parking_spaces": 0,
        "total_of_special_requests": 1,
    }
    result = predict_booking(sample_booking)
    print(result)

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "models"
DATA_PATH = DATA_DIR / "hotel_bookings.csv"
MODEL_PATH = MODEL_DIR / "hotel_booking_model.pkl"

TARGET_COLUMN = "is_canceled"

FEATURE_COLUMNS = [
    "hotel",
    "lead_time",
    "arrival_date_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "meal",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "deposit_type",
    "customer_type",
    "adr",
    "required_car_parking_spaces",
    "total_of_special_requests",
]

CATEGORICAL_COLUMNS = [
    "hotel",
    "arrival_date_month",
    "meal",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "deposit_type",
    "customer_type",
]

NUMERIC_COLUMNS = [
    "lead_time",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "adr",
    "required_car_parking_spaces",
    "total_of_special_requests",
]


def create_sample_dataset(path: Path) -> pd.DataFrame:
    """Create a realistic starter dataset when the real CSV is not present."""
    rng = np.random.default_rng(42)
    rows = 500

    data = pd.DataFrame(
        {
            "hotel": rng.choice(["Resort Hotel", "City Hotel"], rows),
            "lead_time": rng.integers(0, 365, rows),
            "arrival_date_month": rng.choice(
                [
                    "January",
                    "February",
                    "March",
                    "April",
                    "May",
                    "June",
                    "July",
                    "August",
                    "September",
                    "October",
                    "November",
                    "December",
                ],
                rows,
            ),
            "stays_in_weekend_nights": rng.integers(0, 4, rows),
            "stays_in_week_nights": rng.integers(1, 10, rows),
            "adults": rng.integers(1, 4, rows),
            "children": rng.integers(0, 3, rows),
            "babies": rng.integers(0, 2, rows),
            "meal": rng.choice(["BB", "FB", "HB", "SC"], rows),
            "market_segment": rng.choice(
                ["Direct", "Corporate", "Online TA", "Offline TA/TO", "Groups"],
                rows,
            ),
            "distribution_channel": rng.choice(["Direct", "TA/TO", "Corporate"], rows),
            "reserved_room_type": rng.choice(list("ABCDEFG"), rows),
            "deposit_type": rng.choice(["No Deposit", "Non Refund", "Refundable"], rows),
            "customer_type": rng.choice(
                ["Transient", "Contract", "Transient-Party", "Group"],
                rows,
            ),
            "adr": rng.normal(105, 45, rows).clip(25, 350).round(2),
            "required_car_parking_spaces": rng.integers(0, 2, rows),
            "total_of_special_requests": rng.integers(0, 6, rows),
        }
    )

    risk_score = (
        (data["lead_time"] > 120).astype(int)
        + (data["deposit_type"] == "Non Refund").astype(int)
        + (data["market_segment"].isin(["Online TA", "Groups"])).astype(int)
        - (data["required_car_parking_spaces"] > 0).astype(int)
        - (data["total_of_special_requests"] >= 2).astype(int)
    )
    probability = 1 / (1 + np.exp(-(risk_score - 1.0)))
    data[TARGET_COLUMN] = (rng.random(rows) < probability).astype(int)

    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False)
    return data


def load_dataset() -> pd.DataFrame:
    if DATA_PATH.exists():
        print(f"Loading dataset from {DATA_PATH}")
        return pd.read_csv(DATA_PATH)

    print(f"No dataset found at {DATA_PATH}. Creating a sample dataset.")
    return create_sample_dataset(DATA_PATH)


def validate_dataset(df: pd.DataFrame) -> pd.DataFrame:
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        missing = ", ".join(missing_columns)
        raise ValueError(f"Dataset is missing required columns: {missing}")

    cleaned = df[required_columns].copy()
    cleaned[NUMERIC_COLUMNS] = cleaned[NUMERIC_COLUMNS].fillna(0)
    cleaned[CATEGORICAL_COLUMNS] = cleaned[CATEGORICAL_COLUMNS].fillna("Unknown")
    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(int)
    return cleaned


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_COLUMNS),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_COLUMNS,
            ),
        ]
    )

    classifier = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", classifier),
        ]
    )


def train() -> None:
    df = validate_dataset(load_dataset())
    x = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)

    predictions = pipeline.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipeline,
            "feature_columns": FEATURE_COLUMNS,
            "categorical_columns": CATEGORICAL_COLUMNS,
            "numeric_columns": NUMERIC_COLUMNS,
        },
        MODEL_PATH,
    )

    print(f"Model saved to {MODEL_PATH}")
    print(f"Accuracy: {accuracy:.2%}")
    print(classification_report(y_test, predictions, target_names=["Not canceled", "Canceled"]))


if __name__ == "__main__":
    train()

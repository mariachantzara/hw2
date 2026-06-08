import json
from pathlib import Path

import joblib
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best_model.pkl"
SCALER_PATH = BASE_DIR / "models" / "scaler.pkl"
METADATA_PATH = BASE_DIR / "models" / "preprocessing_metadata.pkl"
DATASET_PATH = BASE_DIR / "data" / "dataset.csv"


model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
metadata = joblib.load(METADATA_PATH)


def preprocess_single_input(user_input):
    if isinstance(user_input, str):
        user_input = json.loads(user_input)

    df = pd.DataFrame([user_input])

    for col, value in metadata["numeric_fill_values"].items():
        if col not in df.columns:
            df[col] = value
        df[col] = df[col].fillna(value)

    for col, value in metadata["categorical_fill_values"].items():
        if col not in df.columns:
            df[col] = value
        df[col] = df[col].fillna(value)

    df = pd.get_dummies(df, drop_first=True)

    df["Engagement"] = df["ProductRelated"] + df["Informational"]
    df["Duration_per_page"] = df["ProductRelated_Duration"] / (
        df["ProductRelated"] + 1
    )

    df = df.reindex(columns=metadata["feature_columns"], fill_value=0)

    X_scaled = scaler.transform(df)

    return X_scaled


def predict_purchase(user_input):
    X_scaled = preprocess_single_input(user_input)

    prediction = model.predict(X_scaled)[0]
    probability = model.predict_proba(X_scaled)[0][1]

    label = "Purchase likely" if prediction == 1 else "Purchase not likely"

    return f"Prediction: {label}. Probability of purchase: {probability * 100:.2f}%."


def dataset_stats(column_name):
    df = pd.read_csv(DATASET_PATH)

    if column_name not in df.columns:
        return f"Column '{column_name}' was not found in the dataset."

    if not pd.api.types.is_numeric_dtype(df[column_name]):
        return f"Column '{column_name}' is not numeric, so summary statistics cannot be computed."

    mean_value = df[column_name].mean()
    median_value = df[column_name].median()
    std_value = df[column_name].std()
    min_value = df[column_name].min()
    max_value = df[column_name].max()

    return (
        f"Statistics for {column_name}: "
        f"mean={mean_value:.4f}, "
        f"median={median_value:.4f}, "
        f"std={std_value:.4f}, "
        f"min={min_value:.4f}, "
        f"max={max_value:.4f}."
    )


if __name__ == "__main__":
    sample_input = {
        "Administrative": 2,
        "Administrative_Duration": 30,
        "Informational": 0,
        "Informational_Duration": 0,
        "ProductRelated": 15,
        "ProductRelated_Duration": 500,
        "BounceRates": 0.02,
        "ExitRates": 0.04,
        "PageValues": 5.0,
        "SpecialDay": 0,
        "Month": "May",
        "OperatingSystems": 2,
        "Browser": 2,
        "Region": 3,
        "TrafficType": 2,
        "VisitorType": "Returning_Visitor",
        "Weekend": False
    }

    print(predict_purchase(sample_input))
    print(dataset_stats("PageValues"))
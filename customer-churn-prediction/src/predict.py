"""
Prediction script to score new customer data.
"""

from __future__ import annotations

import argparse
import pickle
import pandas as pd

from data_preprocessing import clean_data


def load_model(model_path: str):
    """Load a trained model pipeline from disk."""
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    return model


def prepare_input(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and align input data.
    If 'Churn' column exists, it will be dropped.
    """
    cleaned = clean_data(df)
    if "Churn" in cleaned.columns:
        cleaned = cleaned.drop(columns=["Churn"])
    return cleaned


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict customer churn.")
    parser.add_argument(
        "--model",
        type=str,
        default="models/churn_model.pkl",
        help="Path to trained model pipeline",
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to CSV file with new customer data",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="predictions.csv",
        help="Path to save predictions",
    )
    args = parser.parse_args()

    model = load_model(args.model)
    new_data = pd.read_csv(args.input)
    prepared = prepare_input(new_data)

    predictions = model.predict(prepared)
    prediction_labels = ["Yes" if p == 1 else "No" for p in predictions]

    output = new_data.copy()
    output["Churn_Prediction"] = prediction_labels
    output.to_csv(args.output, index=False)

    print(f"Predictions saved to {args.output}")


if __name__ == "__main__":
    main()

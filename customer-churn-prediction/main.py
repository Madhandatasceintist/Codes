"""
End-to-end Customer Churn Prediction pipeline.
"""

from __future__ import annotations

import os
import pickle

import matplotlib.pyplot as plt
import seaborn as sns

from src.data_preprocessing import load_data, clean_data, get_feature_target, build_preprocessor, split_data
from src.model_training import train_models
from src.model_evaluation import evaluate_models, print_results


def run_eda(df):
    """Basic exploratory data analysis plots."""
    sns.set(style="whitegrid")

    # Churn distribution
    plt.figure(figsize=(6, 4))
    sns.countplot(x="Churn", data=df)
    plt.title("Churn Distribution")
    plt.tight_layout()
    plt.show()

    # Monthly charges by churn
    if "MonthlyCharges" in df.columns:
        plt.figure(figsize=(6, 4))
        sns.boxplot(x="Churn", y="MonthlyCharges", data=df)
        plt.title("Monthly Charges by Churn")
        plt.tight_layout()
        plt.show()


def main() -> None:
    data_path = os.path.join("data", "churn_data.csv")
    model_path = os.path.join("models", "churn_model.pkl")

    # 1. Data Loading
    df = load_data(data_path)
    print("Dataset shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print("\nSample rows:")
    print(df.head())

    # 2. Data Cleaning
    df = clean_data(df)

    # 3. Exploratory Data Analysis
    run_eda(df)

    # 4. Feature Engineering
    X, y = get_feature_target(df)
    preprocessor = build_preprocessor(X)
    X_train, X_test, y_train, y_test = split_data(X, y)

    # 5. Model Training
    models = train_models(preprocessor, X_train, y_train)

    # 6. Model Evaluation
    best_name, best_model, results = evaluate_models(models, X_test, y_test)
    print_results(results)
    print(f"\nBest model: {best_name}")

    # 7. Model Saving
    with open(model_path, "wb") as f:
        pickle.dump(best_model, f)
    print(f"Saved best model to {model_path}")


if __name__ == "__main__":
    main()

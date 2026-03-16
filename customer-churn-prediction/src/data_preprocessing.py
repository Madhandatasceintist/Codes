"""
Data loading and preprocessing utilities for the Customer Churn project.
"""

from __future__ import annotations

from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_data(csv_path: str) -> pd.DataFrame:
    """Load churn dataset from a CSV file."""
    df = pd.read_csv(csv_path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean raw data:
    - Convert TotalCharges to numeric
    - Handle missing values
    - Drop identifier column
    """
    cleaned = df.copy()

    # TotalCharges sometimes appears as a string with spaces; coerce to numeric
    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")

    # Fill missing numerical values with median
    for col in ["TotalCharges", "MonthlyCharges", "tenure"]:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].fillna(cleaned[col].median())

    # Fill missing categorical values with mode
    for col in cleaned.select_dtypes(include=["object"]).columns:
        cleaned[col] = cleaned[col].fillna(cleaned[col].mode(dropna=True)[0])

    # Drop customer ID if present
    if "customerID" in cleaned.columns:
        cleaned = cleaned.drop(columns=["customerID"])

    return cleaned


def get_feature_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Split dataframe into features and target."""
    X = df.drop(columns=["Churn"])
    y = df["Churn"].map({"Yes": 1, "No": 0})
    return X, y


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Create preprocessing pipeline for numeric and categorical features."""
    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
    numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )
    return preprocessor


def split_data(
    X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Train/test split with stratification."""
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

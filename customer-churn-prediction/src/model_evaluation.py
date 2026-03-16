"""
Model evaluation utilities.
"""

from __future__ import annotations

from typing import Dict, Tuple

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


def evaluate_models(models: Dict[str, object], X_test, y_test) -> Tuple[str, object, dict]:
    """
    Evaluate each model and return the best one based on accuracy.
    """
    results = {}
    best_name = None
    best_model = None
    best_accuracy = -1.0

    for name, model in models.items():
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        cm = confusion_matrix(y_test, preds)
        report = classification_report(y_test, preds, digits=4)

        results[name] = {
            "accuracy": acc,
            "confusion_matrix": cm,
            "classification_report": report,
        }

        if acc > best_accuracy:
            best_accuracy = acc
            best_name = name
            best_model = model

    return best_name, best_model, results


def print_results(results: dict) -> None:
    """Pretty-print evaluation metrics."""
    for name, metrics in results.items():
        print(f"\nModel: {name}")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print("Confusion Matrix:")
        print(metrics["confusion_matrix"])
        print("Classification Report:")
        print(metrics["classification_report"])

"""Metrik evaluasi untuk klasifikasi churn biner."""

from __future__ import annotations

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_binary_classifier(model, features, target, threshold: float = 0.5):
    """Hitung metrik ranking dan metrik pada threshold yang diberikan."""
    if not 0 < threshold < 1:
        raise ValueError("threshold harus lebih dari 0 dan kurang dari 1.")
    probabilities = model.predict_proba(features)[:, 1]
    predictions = probabilities >= threshold
    return {
        "accuracy": accuracy_score(target, predictions),
        "precision": precision_score(target, predictions, zero_division=0),
        "recall": recall_score(target, predictions, zero_division=0),
        "f1": f1_score(target, predictions, zero_division=0),
        "roc_auc": roc_auc_score(target, probabilities),
        "pr_auc": average_precision_score(target, probabilities),
    }

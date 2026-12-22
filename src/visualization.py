"""Fungsi untuk membuat grafik laporan dan diagnosis model."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve


def plot_confusion_matrix(target, predictions, output_path, title="Confusion matrix"):
    """Simpan confusion matrix berlabel untuk klasifikasi biner."""
    matrix = confusion_matrix(target, predictions, labels=[0, 1])
    figure, axis = plt.subplots(figsize=(5.5, 4.5))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks([0, 1], labels=["Prediksi: tidak churn", "Prediksi: churn"])
    axis.set_yticks([0, 1], labels=["Aktual: tidak churn", "Aktual: churn"])
    axis.set_title(title)
    for row in range(2):
        for column in range(2):
            axis.text(column, row, f"{matrix[row, column]:,}", ha="center", va="center")
    figure.colorbar(image, ax=axis, label="Jumlah pelanggan")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return matrix


def plot_roc_and_precision_recall(target, probabilities, output_path):
    """Simpan kurva ROC dan precision-recall dari skor prediksi."""
    false_positive_rate, true_positive_rate, _ = roc_curve(target, probabilities)
    precision, recall, _ = precision_recall_curve(target, probabilities)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(false_positive_rate, true_positive_rate)
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="grey")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate")
    axes[1].plot(recall, precision)
    axes[1].axhline(np.mean(target), linestyle="--", color="grey")
    axes[1].set(xlabel="Recall", ylabel="Precision")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)

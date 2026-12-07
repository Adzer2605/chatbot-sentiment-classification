"""Metric helpers shared by the test-set notebook and reports."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

LABELS = ("negatif", "netral", "positif")


def compute_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    model_name: str,
    train_time_sec: float | None = None,
    inference_time_sec: float | None = None,
) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    report = classification_report(
        y_true,
        y_pred,
        target_names=list(LABELS),
        output_dict=True,
        zero_division=0,
    )

    return {
        "model": model_name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "weighted_precision": float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "weighted_recall": float(
            recall_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "per_class": {
            label: {
                "precision": float(report[label]["precision"]),
                "recall": float(report[label]["recall"]),
                "f1": float(report[label]["f1-score"]),
                "support": int(report[label]["support"]),
            }
            for label in LABELS
        },
        "train_time_sec": train_time_sec,
        "inference_time_sec": inference_time_sec,
        "n_samples": int(len(y_true)),
    }


def save_confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    output_path: str | Path,
    title: str,
) -> None:
    matrix = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=range(len(LABELS)),
        yticks=range(len(LABELS)),
        xticklabels=LABELS,
        yticklabels=LABELS,
        xlabel="Prediksi",
        ylabel="Aktual",
        title=title,
    )
    threshold = matrix.max() / 2
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(
                col,
                row,
                f"{matrix[row, col]:,}",
                ha="center",
                va="center",
                color="white" if matrix[row, col] > threshold else "black",
            )
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_comparison_chart(rows: Sequence[dict], output_path: str | Path) -> None:
    frame = pd.DataFrame(rows).set_index("model")
    metrics = ["accuracy", "macro_f1", "weighted_f1"]
    ax = frame[metrics].plot(
        kind="bar",
        figsize=(9, 4.6),
        color=["#4C78A8", "#F58518", "#54A24B"],
        width=0.78,
    )
    ax.set_ylim(0, 1)
    ax.set_ylabel("Skor")
    ax.set_xlabel("")
    ax.set_title("Perbandingan Model pada Test Set")
    ax.legend(["Accuracy", "Macro F1", "Weighted F1"], loc="lower right")
    ax.grid(axis="y", alpha=0.25)
    plt.xticks(rotation=12, ha="right")
    fig = ax.get_figure()
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

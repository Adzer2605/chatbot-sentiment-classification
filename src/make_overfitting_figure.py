"""Build the train/validation/test overfitting-check figure and summary."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

MODEL_FILES = (
    (
        "Linear SVM (Tuned)",
        "val_metrics_baseline_tuned.json",
        "test_metrics_baseline.json",
    ),
    (
        "XGBoost (Tuned)",
        "val_metrics_advanced_tuned.json",
        "test_metrics_advanced.json",
    ),
    (
        "Bi-LSTM (Final)",
        "val_metrics_dl_final.json",
        "test_metrics_dl.json",
    ),
)

SPLITS = ("Train", "Validation", "Test")
SPLIT_COLORS = ("#94A3B8", "#F59E0B", "#16A34A")


def load_json(name: str) -> dict:
    with open(ROOT / "models" / name, encoding="utf-8") as file:
        return json.load(file)


def build_summary() -> list[dict]:
    rows = []
    for name, val_file, test_file in MODEL_FILES:
        val = load_json(val_file)
        test = load_json(test_file)
        rows.append(
            {
                "model": name,
                "train_accuracy": float(val["train_accuracy"]),
                "validation_accuracy": float(val["val_accuracy"]),
                "test_accuracy": float(test["accuracy"]),
                "train_macro_f1": float(val["train_macro_f1"]),
                "validation_macro_f1": float(val["val_macro_f1"]),
                "test_macro_f1": float(test["macro_f1"]),
                "gap_accuracy": float(val["train_accuracy"] - test["accuracy"]),
                "gap_macro_f1": float(val["train_macro_f1"] - test["macro_f1"]),
            }
        )
    return rows


def save_figure(rows: list[dict], output_path: Path) -> None:
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(13, 7),
        sharey=True,
        constrained_layout=True,
    )

    for column, row in enumerate(rows):
        for row_index, (metric_label, split_keys, gap_key) in enumerate(
            (
                ("Accuracy", ("train_accuracy", "validation_accuracy", "test_accuracy"), "gap_accuracy"),
                ("Macro F1", ("train_macro_f1", "validation_macro_f1", "test_macro_f1"), "gap_macro_f1"),
            )
        ):
            ax = axes[row_index, column]
            values = [row[key] for key in split_keys]
            bars = ax.bar(
                SPLITS,
                values,
                color=SPLIT_COLORS,
                width=0.62,
            )
            for bar, value in zip(bars, values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + 0.015,
                    f"{value:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

            gap = row[gap_key] * 100
            ax.text(
                0.02,
                0.96,
                f"Gap train–test: {gap:.1f} pp",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=8,
                color="#334155",
            )
            ax.set_ylim(0, 1)
            ax.grid(axis="y", alpha=0.25)
            ax.tick_params(axis="x", labelsize=8)
            ax.tick_params(axis="y", labelsize=8)

            if row_index == 0:
                ax.set_title(
                    row["model"],
                    fontsize=10,
                    fontweight="bold",
                )
            if column == 0:
                ax.set_ylabel(metric_label, fontsize=9)

    fig.suptitle(
        "Cek Overfitting — Train vs Validation vs Test",
        fontsize=14,
        fontweight="bold",
    )
    fig.text(
        0.5,
        -0.015,
        "Gap = skor Train − Test. Semakin besar gap, semakin kuat indikasi overfitting.",
        ha="center",
        va="top",
        fontsize=8,
        color="#475569",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    rows = build_summary()
    summary_path = ROOT / "models" / "overfitting_summary.json"
    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(rows, file, indent=2)

    figure_path = ROOT / "reports" / "figures" / "overfitting_check.png"
    save_figure(rows, figure_path)

    for row in rows:
        print(
            f"{row['model']:<22} "
            f"gap_acc={row['gap_accuracy'] * 100:.2f} pp "
            f"gap_f1={row['gap_macro_f1'] * 100:.2f} pp"
        )
    print(f"Saved {summary_path}")
    print(f"Saved {figure_path}")


if __name__ == "__main__":
    main()

"""Evaluate the three final models on the held-out test set."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.base import clone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dl_model import BiLSTMModel  # noqa: E402
from src.evaluation import (  # noqa: E402
    compute_metrics,
    save_comparison_chart,
    save_confusion_matrix,
)

LABELS = ("negatif", "netral", "positif")


def load_config() -> dict:
    with open(ROOT / "models" / "prep_config.json", encoding="utf-8") as file:
        return json.load(file)


def load_json(name: str) -> dict:
    with open(ROOT / "models" / name, encoding="utf-8") as file:
        return json.load(file)


def predict_xgb(model, vectorizer, clean_texts, numeric_features):
    tfidf = vectorizer.transform(clean_texts)
    numeric = csr_matrix(np.asarray(numeric_features, dtype=np.float32))
    features = hstack([tfidf, numeric]).tocsr()
    return model.predict(features)


def main() -> None:
    config = load_config()
    label2id = config["label2id"]
    id2label = {value: key for key, value in label2id.items()}

    test_df = pd.read_csv(ROOT / "data" / "processed" / "test.csv")
    test_df["clean"] = test_df["clean"].fillna("")
    y_true = test_df["sentiment"].map(label2id).to_numpy()
    clean_texts = test_df["clean"].tolist()
    numeric_features = test_df[["contentLength", "n_excl"]].to_numpy()

    model_svm = joblib.load(ROOT / "models" / "baseline_linear_svm_tuned.joblib")
    model_xgb = joblib.load(ROOT / "models" / "advanced_xgboost_tuned.joblib")
    vectorizer = joblib.load(ROOT / "models" / "tfidf_vectorizer.joblib")
    model_dl = BiLSTMModel(
        ROOT / "models" / "dl_bilstm_final.pt",
        ROOT / "models" / "vocab_bilstm.json",
    )

    # Final-fit time for the SVM pipeline; the saved model is not changed.
    train_df = pd.read_csv(ROOT / "data" / "processed" / "train.csv")
    train_df["clean"] = train_df["clean"].fillna("")
    y_train = train_df["sentiment"].map(label2id).to_numpy()
    start = time.perf_counter()
    clone(model_svm).fit(train_df["clean"].tolist(), y_train)
    svm_fit_time = time.perf_counter() - start

    start = time.perf_counter()
    y_pred_svm = model_svm.predict(clean_texts)
    svm_inference_time = time.perf_counter() - start

    start = time.perf_counter()
    y_pred_xgb = predict_xgb(
        model_xgb,
        vectorizer,
        clean_texts,
        numeric_features,
    )
    xgb_inference_time = time.perf_counter() - start

    start = time.perf_counter()
    y_pred_dl = model_dl.predict_proba(clean_texts).argmax(axis=1)
    dl_inference_time = time.perf_counter() - start

    baseline_metrics = compute_metrics(
        y_true,
        y_pred_svm,
        "Linear SVM (Tuned)",
        train_time_sec=svm_fit_time,
        inference_time_sec=svm_inference_time,
    )
    baseline_metrics["optimization_time_sec"] = load_json(
        "val_metrics_baseline_tuned.json"
    )["search_time_sec"]

    advanced_metrics = compute_metrics(
        y_true,
        y_pred_xgb,
        "XGBoost (Tuned)",
        train_time_sec=load_json("val_metrics_advanced_tuned.json")["train_time_sec"],
        inference_time_sec=xgb_inference_time,
    )
    advanced_metrics["optimization_time_sec"] = (
        load_json("val_metrics_advanced_tuned.json")["search_time_sec"]
        + load_json("val_metrics_advanced_tuned.json")["train_time_sec"]
    )

    dl_metrics = compute_metrics(
        y_true,
        y_pred_dl,
        "Bi-LSTM (Final)",
        train_time_sec=load_json("val_metrics_dl_final.json")["train_time_sec"],
        inference_time_sec=dl_inference_time,
    )
    dl_metrics["optimization_time_sec"] = load_json("val_metrics_dl_final.json")[
        "train_time_sec"
    ] + sum(
        experiment["train_time_sec"]
        for experiment in load_json("val_metrics_dl_final.json")["experiments"]
    )

    rows = [baseline_metrics, advanced_metrics, dl_metrics]
    for row in rows:
        row["model"] = row["model"]
        print(
            f"{row['model']:<22} "
            f"acc={row['accuracy']:.4f} macro_f1={row['macro_f1']:.4f} "
            f"weighted_f1={row['weighted_f1']:.4f} "
            f"train={row['train_time_sec']:.2f}s inf={row['inference_time_sec']:.2f}s"
        )

    for row, name in zip(
        rows,
        ["baseline", "advanced", "dl"],
    ):
        with open(ROOT / "models" / f"test_metrics_{name}.json", "w", encoding="utf-8") as file:
            json.dump(row, file, indent=2)

    with open(ROOT / "models" / "test_metrics_comparison.json", "w", encoding="utf-8") as file:
        json.dump(rows, file, indent=2)

    for row, y_pred, name, title in zip(
        rows,
        [y_pred_svm, y_pred_xgb, y_pred_dl],
        ["baseline", "advanced", "dl"],
        [
            "Linear SVM Tuned - Test Set",
            "XGBoost Tuned - Test Set",
            "Bi-LSTM Final - Test Set",
        ],
    ):
        save_confusion_matrix(
            y_true,
            y_pred,
            ROOT / "reports" / "figures" / f"test_confusion_{name}.png",
            title,
        )

    save_comparison_chart(
        [
            {
                "model": row["model"],
                "accuracy": row["accuracy"],
                "macro_f1": row["macro_f1"],
                "weighted_f1": row["weighted_f1"],
            }
            for row in rows
        ],
        ROOT / "reports" / "figures" / "test_model_comparison.png",
    )

    predictions = test_df[["clean", "sentiment", "appName"]].copy()
    predictions["pred_svm"] = [id2label[int(value)] for value in y_pred_svm]
    predictions["pred_xgb"] = [id2label[int(value)] for value in y_pred_xgb]
    predictions["pred_dl"] = [id2label[int(value)] for value in y_pred_dl]
    predictions.to_csv(
        ROOT / "reports" / "test_predictions.csv",
        index=False,
        encoding="utf-8",
    )

    print("Saved test metrics, figures, and reports/test_predictions.csv")


if __name__ == "__main__":
    main()

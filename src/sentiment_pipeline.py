"""Inference wrappers for the three trained sentiment models."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack

LABELS = ("negatif", "netral", "positif")


def _softmax(scores: np.ndarray) -> np.ndarray:
    scores = np.atleast_2d(np.asarray(scores, dtype=np.float64))
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    return exp / exp.sum(axis=1, keepdims=True)


def labels_from_proba(probabilities: np.ndarray) -> list[str]:
    indices = np.asarray(probabilities).argmax(axis=1)
    return [LABELS[int(index)] for index in indices]


class SVMModel:
    """Linear SVM pipeline (TF-IDF + LinearSVC)."""

    def __init__(self, model_path: str | Path):
        self.pipeline = joblib.load(model_path)

    def predict_proba(self, clean_texts: Sequence[str]) -> np.ndarray:
        scores = self.pipeline.decision_function(list(clean_texts))
        return _softmax(scores)

    def predict(self, clean_texts: Sequence[str]) -> list[str]:
        return labels_from_proba(self.predict_proba(clean_texts))


class XGBModel:
    """Tuned XGBoost model over TF-IDF plus numeric review features."""

    def __init__(self, model_path: str | Path, vectorizer_path: str | Path):
        self.model = joblib.load(model_path)
        self.vectorizer = joblib.load(vectorizer_path)

    def predict_proba(
        self,
        clean_texts: Sequence[str],
        numeric_features: Sequence[Sequence[float]],
    ) -> np.ndarray:
        tfidf = self.vectorizer.transform(list(clean_texts))
        numeric = csr_matrix(np.asarray(numeric_features, dtype=np.float32))
        features = hstack([tfidf, numeric]).tocsr()
        return self.model.predict_proba(features)

    def predict(
        self,
        clean_texts: Sequence[str],
        numeric_features: Sequence[Sequence[float]],
    ) -> list[str]:
        return labels_from_proba(self.predict_proba(clean_texts, numeric_features))

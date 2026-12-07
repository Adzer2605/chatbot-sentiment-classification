"""Bi-LSTM loading and inference for the optimized deep learning model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from .sentiment_pipeline import LABELS, labels_from_proba


class SentimentBiLSTM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 64,
        num_layers: int = 2,
        num_classes: int = 3,
        dropout: float = 0.3,
        head_dropout: float = 0.4,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.embed_drop = nn.Dropout(dropout)
        self.bilstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc1 = nn.Linear(hidden_dim * 4, 64)
        self.relu = nn.ReLU()
        self.head_drop = nn.Dropout(head_dropout)
        self.fc_out = nn.Linear(64, num_classes)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        mask = token_ids != self.pad_idx
        embedded = self.embed_drop(self.embedding(token_ids))
        lstm_out, _ = self.bilstm(embedded)

        mask_float = mask.unsqueeze(-1).float()
        lengths = mask_float.sum(dim=1).clamp(min=1.0)
        mean_pool = (lstm_out * mask_float).sum(dim=1) / lengths

        masked = lstm_out.masked_fill(~mask.unsqueeze(-1), -1e9)
        max_pool, _ = masked.max(dim=1)

        pooled = torch.cat([mean_pool, max_pool], dim=1)
        hidden = self.head_drop(self.relu(self.fc1(pooled)))
        return self.fc_out(hidden)


def _softmax(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


class BiLSTMModel:
    def __init__(
        self,
        checkpoint_path: str | Path,
        vocab_path: str | Path,
        device: str | None = None,
    ):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        with open(vocab_path, encoding="utf-8") as file:
            self.vocab = json.load(file)

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=False,
        )
        config = checkpoint["config"]
        self.max_len = int(config.get("max_len", 64))
        self.pad_id = int(self.vocab["<PAD>"])
        self.oov_id = int(self.vocab["<OOV>"])

        self.model = SentimentBiLSTM(
            vocab_size=len(self.vocab),
            embed_dim=int(config.get("embed_dim", 128)),
            hidden_dim=int(config.get("hidden_dim", 64)),
            num_layers=int(config.get("num_layers", 2)),
            num_classes=int(config.get("num_classes", 3)),
            dropout=float(config.get("dropout", 0.3)),
            head_dropout=float(config.get("head_dropout", 0.4)),
            pad_idx=self.pad_id,
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    def _encode(self, clean_texts: Sequence[str]) -> np.ndarray:
        sequences = np.full(
            (len(clean_texts), self.max_len),
            self.pad_id,
            dtype=np.int64,
        )
        for row, text in enumerate(clean_texts):
            token_ids = [
                self.vocab.get(token, self.oov_id)
                for token in str(text).split()
            ][: self.max_len]
            if token_ids:
                sequences[row, : len(token_ids)] = token_ids
        return sequences

    def predict_proba(
        self,
        clean_texts: Sequence[str],
        batch_size: int = 256,
    ) -> np.ndarray:
        if not clean_texts:
            return np.empty((0, len(LABELS)))

        sequences = self._encode(clean_texts)
        batches = []
        with torch.no_grad():
            for start in range(0, len(sequences), batch_size):
                batch = torch.from_numpy(
                    sequences[start : start + batch_size]
                ).to(self.device)
                logits = self.model(batch).cpu().numpy()
                batches.append(_softmax(logits))
        return np.vstack(batches)

    def predict(self, clean_texts: Sequence[str]) -> list[str]:
        return labels_from_proba(self.predict_proba(clean_texts))

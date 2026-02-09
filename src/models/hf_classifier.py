"""
Hugging Face classifier wrapper (binary + multi-label/multi-class).

Returns per-label scores with shape (n, K).
Downstream code decides how to project those scores into a binary p(toxic)
when the dataset labels are binary.

We also expose id2label/label2id from the model config where available,
so the run artifacts are self-describing (important for report defensibility).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Optional, Dict

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


Activation = Literal["auto", "softmax", "sigmoid"]


@dataclass(frozen=True)
class ModelSpec:
    name: str
    hf_id: str
    max_length: int = 256
    batch_size: int = 32
    activation: Activation = "auto"


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class HFTextClassifier:
    def __init__(self, spec: ModelSpec):
        self.spec = spec
        self.device = get_device()

        self.tokenizer = AutoTokenizer.from_pretrained(spec.hf_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(spec.hf_id).to(self.device)
        self.model.eval()

        self.num_labels = int(getattr(self.model.config, "num_labels", 2))

        # Model label metadata (not always populated, but often is).
        # We store it to make results defensible and self-contained.
        raw_id2label = getattr(self.model.config, "id2label", None) or {}
        raw_label2id = getattr(self.model.config, "label2id", None) or {}

        # Normalise keys to int where possible
        self.id2label: Dict[int, str] = {}
        for k, v in raw_id2label.items():
            try:
                self.id2label[int(k)] = str(v)
            except Exception:
                pass

        self.label2id: Dict[str, int] = {}
        for k, v in raw_label2id.items():
            try:
                self.label2id[str(k)] = int(v)
            except Exception:
                pass

    def _logits_to_scores(self, logits: torch.Tensor) -> torch.Tensor:
        act = self.spec.activation
        if act == "auto":
            act = "softmax" if logits.shape[-1] == 2 else "sigmoid"

        if act == "softmax":
            return torch.softmax(logits, dim=-1)
        if act == "sigmoid":
            return torch.sigmoid(logits)

        raise ValueError(f"Unknown activation: {self.spec.activation}")

    @torch.no_grad()
    def predict_scores(self, texts: List[str]) -> np.ndarray:
        scores_all: List[np.ndarray] = []

        for i in range(0, len(texts), self.spec.batch_size):
            batch = texts[i : i + self.spec.batch_size]
            enc = self.tokenizer(
                batch,
                truncation=True,
                padding=True,
                max_length=self.spec.max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}

            logits = self.model(**enc).logits
            scores = self._logits_to_scores(logits).cpu().numpy()
            scores_all.append(scores)

        return np.vstack(scores_all)

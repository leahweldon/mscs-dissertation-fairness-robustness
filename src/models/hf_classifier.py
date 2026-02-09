"""
Hugging Face classifier wrapper.

Why this exists:
- We want a consistent interface across models (HAP-38M, RoBERTa baseline, later multiclass).
- We want batched inference, predictable outputs, and clean logging.

This wrapper returns probabilities for class 0 and class 1 (binary).
We will extend this later for multi-class outputs in a separate module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


@dataclass(frozen=True)
class ModelSpec:
    """
    Minimal model specification.

    name: friendly identifier used in logs/plots
    hf_id: Hugging Face model id
    max_length: truncation length for tokenisation
    batch_size: inference batch size
    """
    name: str
    hf_id: str
    max_length: int = 256
    batch_size: int = 32


def get_device() -> str:
    """Prefer CUDA if available, else Apple MPS, else CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class HFTextClassifier:
    """
    A small wrapper around AutoTokenizer + AutoModelForSequenceClassification.

    This avoids pipeline() overhead and keeps control over batching and outputs.
    """

    def __init__(self, spec: ModelSpec):
        self.spec = spec
        self.device = get_device()

        # Load once per run (expensive)
        self.tokenizer = AutoTokenizer.from_pretrained(spec.hf_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(spec.hf_id).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """
        Return probabilities with shape (n, 2): [p0, p1].

        Assumes the model has exactly 2 output labels.
        """
        probs_all: List[np.ndarray] = []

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

            logits = self.model(**enc).logits  # (bs, num_labels)
            if logits.shape[-1] != 2:
                raise ValueError(
                    f"Expected binary classifier (2 labels), got logits shape {tuple(logits.shape)} "
                    f"for model {self.spec.hf_id}"
                )

            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            probs_all.append(probs)

        return np.vstack(probs_all)

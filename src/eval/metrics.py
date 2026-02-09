"""
Core evaluation metrics for binary toxicity classification.

We compute:
- Macro F1
- ROC AUC (if both classes are present)
- Confusion matrix counts (TN, FP, FN, TP)
- FPR and FNR (useful for moderation-style fairness framing)

Notes:
- On small datasets, metrics are noisy. On large datasets, they stabilise.
- We keep this module independent so models/datasets can be swapped easily.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score, roc_auc_score


@dataclass(frozen=True)
class BinaryMetrics:
    f1_macro: float
    auc: float | None
    confusion: Dict[str, int]
    report: Dict[str, Any]
    fpr: float
    fnr: float


def compute_binary_metrics(y_true: np.ndarray, p1: np.ndarray, threshold: float = 0.5) -> BinaryMetrics:
    """
    Compute binary classification metrics given:
    - y_true: 0/1 ground-truth labels
    - p1: probability for class 1 (toxic)
    - threshold: decision threshold for predicting toxic

    Returns a BinaryMetrics object that can be serialised to JSON.
    """
    y_true = y_true.astype(int)
    y_pred = (p1 >= threshold).astype(int)

    # Confusion matrix order: [[TN, FP], [FN, TP]]
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    # Error rates used heavily in fairness/moderation contexts
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    f1 = float(f1_score(y_true, y_pred, average="macro"))

    auc = None
    try:
        # AUC requires both classes present
        auc = float(roc_auc_score(y_true, p1))
    except Exception:
        auc = None

    report = classification_report(y_true, y_pred, digits=3, output_dict=True, zero_division=0)

    return BinaryMetrics(
        f1_macro=f1,
        auc=auc,
        confusion={"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        report=report,
        fpr=float(fpr),
        fnr=float(fnr),
    )

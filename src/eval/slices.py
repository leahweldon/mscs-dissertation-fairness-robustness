from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
from sklearn.metrics import f1_score, confusion_matrix, roc_auc_score


@dataclass(frozen=True)
class SliceMetrics:
    n: int
    f1_macro: float
    auc: float | None
    fpr: float
    fnr: float
    confusion: Dict[str, int]


def compute_slice_metrics(y_true: np.ndarray, p1: np.ndarray, threshold: float = 0.5) -> SliceMetrics:
    y_pred = (p1 >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    f1 = float(f1_score(y_true, y_pred, average="macro"))

    auc = None
    try:
        auc = float(roc_auc_score(y_true, p1))
    except Exception:
        auc = None

    return SliceMetrics(
        n=int(len(y_true)),
        f1_macro=f1,
        auc=auc,
        fpr=float(fpr),
        fnr=float(fnr),
        confusion={"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    )


def group_indices(values: List[str]) -> Dict[str, List[int]]:
    groups: Dict[str, List[int]] = {}
    for i, v in enumerate(values):
        key = (v or "").strip()
        if key == "":
            key = "(missing)"
        groups.setdefault(key, []).append(i)
    return groups

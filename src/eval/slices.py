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


def demographic_parity_gaps(
    metrics_by_group: Dict[str, SliceMetrics],
    min_n: int = 20,
) -> Optional[Dict[str, float]]:
    """
    Returns max-min FPR and FNR gaps across slices with at least min_n samples.
    These are standard fairness metrics: equalized odds requires both gaps ~= 0.
    Returns None if fewer than 2 qualifying groups.
    """
    eligible = {k: m for k, m in metrics_by_group.items() if m.n >= min_n}
    if len(eligible) < 2:
        return None

    fprs = [m.fpr for m in eligible.values()]
    fnrs = [m.fnr for m in eligible.values()]

    worst_fpr_group = max(eligible, key=lambda k: eligible[k].fpr)
    worst_fnr_group = max(eligible, key=lambda k: eligible[k].fnr)

    return {
        "fpr_gap": max(fprs) - min(fprs),
        "fnr_gap": max(fnrs) - min(fnrs),
        "worst_fpr_group": worst_fpr_group,
        "worst_fnr_group": worst_fnr_group,
        "n_groups": len(eligible),
    }

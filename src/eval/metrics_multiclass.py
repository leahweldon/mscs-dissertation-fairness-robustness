from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score,
    cohen_kappa_score,
)


@dataclass(frozen=True)
class MulticlassMetrics:
    accuracy: float
    f1_macro: float
    cohen_kappa: float
    confusion: Dict[str, Any]
    report: Dict[str, Any]
    n: int
    # bootstrap 95% CI on accuracy and F1 (None if not computed)
    accuracy_ci_low: Optional[float]
    accuracy_ci_high: Optional[float]
    f1_macro_ci_low: Optional[float]
    f1_macro_ci_high: Optional[float]


def _bootstrap_ci_multiclass(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float, float]:
    """Bootstrap CI for accuracy and F1 macro simultaneously."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    acc_boots, f1_boots = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, yp = y_true[idx], y_pred[idx]
        acc_boots.append(float(accuracy_score(yt, yp)))
        f1_boots.append(float(f1_score(yt, yp, average="macro", zero_division=0)))
    return (
        float(np.quantile(acc_boots, 0.025)),
        float(np.quantile(acc_boots, 0.975)),
        float(np.quantile(f1_boots, 0.025)),
        float(np.quantile(f1_boots, 0.975)),
    )


def compute_multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
    bootstrap: bool = True,
    n_boot: int = 2000,
    seed: int = 42,
) -> MulticlassMetrics:
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    kappa = float(cohen_kappa_score(y_true, y_pred))
    report = classification_report(y_true, y_pred, digits=3, output_dict=True, zero_division=0)

    acc_lo = acc_hi = f1_lo = f1_hi = None
    if bootstrap and len(y_true) >= 10:
        acc_lo, acc_hi, f1_lo, f1_hi = _bootstrap_ci_multiclass(y_true, y_pred, num_classes, n_boot, seed)

    return MulticlassMetrics(
        accuracy=acc,
        f1_macro=f1,
        cohen_kappa=kappa,
        confusion={"matrix": cm.tolist(), "num_classes": num_classes},
        report=report,
        n=int(len(y_true)),
        accuracy_ci_low=acc_lo,
        accuracy_ci_high=acc_hi,
        f1_macro_ci_low=f1_lo,
        f1_macro_ci_high=f1_hi,
    )

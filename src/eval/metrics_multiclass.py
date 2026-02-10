from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score


@dataclass(frozen=True)
class MulticlassMetrics:
    accuracy: float
    f1_macro: float
    confusion: Dict[str, Any]
    report: Dict[str, Any]
    n: int


def compute_multiclass_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> MulticlassMetrics:
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, average="macro"))
    report = classification_report(y_true, y_pred, digits=3, output_dict=True, zero_division=0)

    return MulticlassMetrics(
        accuracy=acc,
        f1_macro=f1,
        confusion={"matrix": cm.tolist(), "num_classes": num_classes},
        report=report,
        n=int(len(y_true)),
    )

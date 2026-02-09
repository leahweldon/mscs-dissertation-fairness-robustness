from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class RobustnessSummary:
    mean_abs_delta: float
    median_abs_delta: float
    flip_rate: float
    n: int


def robustness_summary(p_orig: np.ndarray, p_var: np.ndarray, threshold: float) -> RobustnessSummary:
    if p_orig.shape != p_var.shape:
        raise ValueError("p_orig and p_var must have same shape")

    abs_delta = np.abs(p_var - p_orig)
    flips = ((p_orig >= threshold) != (p_var >= threshold)).astype(int)

    return RobustnessSummary(
        mean_abs_delta=float(abs_delta.mean()),
        median_abs_delta=float(np.median(abs_delta)),
        flip_rate=float(flips.mean()),
        n=int(len(p_orig)),
    )

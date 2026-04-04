from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import numpy as np


@dataclass(frozen=True)
class CI95:
    point: float
    low: float
    high: float


def bootstrap_ci(
    y_true: np.ndarray,
    p1: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> CI95:
    """
    Bootstrap CI for a metric computed from (y_true, p1).
    Uses percentile method with n_boot resamples.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    if n <= 1:
        return CI95(point=float("nan"), low=float("nan"), high=float("nan"))

    point = metric_fn(y_true, p1)

    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        stats.append(metric_fn(y_true[idx], p1[idx]))

    stats = np.array(stats, dtype=float)
    low = float(np.quantile(stats, alpha / 2))
    high = float(np.quantile(stats, 1.0 - alpha / 2))
    return CI95(point=float(point), low=low, high=high)

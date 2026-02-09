from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Any, Tuple
import numpy as np


@dataclass(frozen=True)
class CI95:
    low: float
    high: float


def bootstrap_ci(
    y_true: np.ndarray,
    p1: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 500,
    seed: int = 42,
) -> CI95:
    """
    Generic bootstrap CI for a metric computed from (y_true, p1).

    We resample indices with replacement and compute the metric each time.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    if n <= 1:
        return CI95(low=float("nan"), high=float("nan"))

    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        stats.append(metric_fn(y_true[idx], p1[idx]))

    stats = np.array(stats, dtype=float)
    low = float(np.quantile(stats, 0.025))
    high = float(np.quantile(stats, 0.975))
    return CI95(low=low, high=high)

"""
Score projection utilities.

Many toxicity models are multi-label (K outputs). Our dataset labels are often binary.
We therefore define a defensible projection from K scores -> a single p(toxic).

Strategies:
- "binary": use scores[:,1] (for K=2)
- "max": max over selected indices
- "mean": mean over selected indices
- "any": 1 - product(1 - p_i) over selected indices (probability any toxic label holds)
"""

from __future__ import annotations

from typing import List, Optional, Literal
import numpy as np

Projection = Literal["binary", "max", "mean", "any"]


def project_to_binary(scores: np.ndarray, method: Projection, positive_indices: Optional[List[int]] = None) -> np.ndarray:
    """
    scores: shape (n, K)
    returns p1: shape (n,)
    """
    n, k = scores.shape
    if method == "binary":
        if k != 2:
            raise ValueError(f"binary projection requires K=2, got K={k}")
        return scores[:, 1]

    if positive_indices is None:
        # default: treat all labels as "toxic-related"
        positive_indices = list(range(k))

    s = scores[:, positive_indices]

    if method == "max":
        return np.max(s, axis=1)

    if method == "mean":
        return np.mean(s, axis=1)

    if method == "any":
        # probability of any toxic label being present (assuming independent sigmoid outputs)
        return 1.0 - np.prod(1.0 - s, axis=1)

    raise ValueError(f"Unknown projection method: {method}")

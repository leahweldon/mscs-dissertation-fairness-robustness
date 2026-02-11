from __future__ import annotations

from typing import Optional, List
import numpy as np


def project_to_binary(
    scores: np.ndarray,
    method: str = "binary",
    positive_indices: Optional[List[int]] = None,
) -> np.ndarray:
    """
    Project per-class scores (n, K) into a binary probability p1 (n,).

    Supported methods:
      - "binary": K must be 2, p1 = scores[:, 1]  (standard softmax binary)
      - "any":    K can be >=2, p1 = max(scores[:, :])  (multi-label style "any toxic dimension")
      - "indices":K can be >=2, p1 = max(scores[:, positive_indices])
                 (use a subset of labels, e.g. only the 'toxicity' head)

    Notes:
      - For sigmoid multi-label models, `scores` should already be probabilities in [0,1].
      - For softmax multi-class models, `scores` are probabilities summing to 1.
    """
    scores = np.asarray(scores)
    if scores.ndim != 2:
        raise ValueError(f"scores must be 2D (n,K), got shape {scores.shape}")

    n, k = scores.shape
    method = str(method).strip().lower()

    if method == "binary":
        if k != 2:
            raise ValueError(f"binary projection requires K=2, got K={k}")
        return scores[:, 1].astype(float)

    if method == "any":
        # Treat any label activation as "toxicness"
        return scores.max(axis=1).astype(float)

    if method == "indices":
        if not positive_indices:
            raise ValueError("indices projection requires positive_indices=[...]")
        idx = [int(i) for i in positive_indices if 0 <= int(i) < k]
        if not idx:
            raise ValueError(f"indices projection got no valid indices for K={k}: {positive_indices}")
        # If multiple indices, use max so it's still a probability-like "any within this subset"
        return scores[:, idx].max(axis=1).astype(float)

    raise ValueError(f"Unknown projection method: {method}")

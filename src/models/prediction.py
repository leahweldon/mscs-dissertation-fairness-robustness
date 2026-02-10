from __future__ import annotations

import numpy as np


def scores_to_pred(scores: np.ndarray) -> np.ndarray:
    """
    Convert per-class scores into predicted labels for multiclass.
    For softmax models, argmax is natural.
    For sigmoid multi-label, argmax is still a useful 'most likely label' proxy.
    """
    return np.argmax(scores, axis=1).astype(int)

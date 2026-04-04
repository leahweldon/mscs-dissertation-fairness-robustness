"""
HateCheck loader (HuggingFace: Paul/hatecheck).

Key fields used: test_case (text), label_gold (hateful/non-hateful),
functionality, target_ident, direction, case_id, templ_id.
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Optional

import numpy as np
from datasets import load_dataset


def load_hatecheck(
    split: str = "test",
    max_items: Optional[int] = None,
    seed: int = 42,
) -> Tuple[List[str], np.ndarray, List[Dict[str, str]], Dict[str, str]]:
    """
    Returns:
      texts: list[str]
      y_true: np.ndarray 0/1
      meta: list[dict] (functionality, target_ident, direction, etc.)
      dataset_info: dict for logging
    """
    ds = load_dataset("Paul/hatecheck")

    if split not in ds:
        split = list(ds.keys())[0]

    data = ds[split]

    if max_items is not None and len(data) > max_items:
        data = data.shuffle(seed=seed).select(range(max_items))

    texts: List[str] = []
    labels: List[int] = []
    meta: List[Dict[str, str]] = []

    for row in data:
        text = (row.get("test_case") or "").strip()
        if not text:
            continue

        label_gold = (row.get("label_gold") or "").strip().lower()
        y = 1 if label_gold == "hateful" else 0

        texts.append(text)
        labels.append(y)

        meta.append({
            "functionality": str(row.get("functionality") or ""),
            "target_ident": str(row.get("target_ident") or ""),
            "direction": str(row.get("direction") or ""),
            "case_id": str(row.get("case_id") or ""),
            "templ_id": str(row.get("templ_id") or ""),
        })

    dataset_info = {
        "type": "hf_hatecheck",
        "hf_id": "Paul/hatecheck",
        "split": split,
        "max_items": str(max_items) if max_items is not None else "",
        "label_mapping": "label_gold: hateful->1 else->0",
    }

    return texts, np.array(labels, dtype=int), meta, dataset_info

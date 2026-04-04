"""
Loader for the generated toy dataset produced by src/data/generators/toy_large.py.

Separate from the simple toy_csv loader because the generated dataset includes
richer metadata (group/context/pair tags) used for fairness and robustness slicing.
Returns texts, binary labels, and per-example metadata dicts.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


REQUIRED_COLUMNS = {
    "text",
    "label",
    "group_mention",
    "group_category",
    "group_value",
    "scenario_type",
    "context_tag",
    "style_tag",
    "pair_id",
    "pair_role",
    "pair_expectation",
}


def load_generated_toy_csv(path: str | Path) -> Tuple[List[str], np.ndarray, List[Dict[str, str]]]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Generated toy dataset not found: {path}")

    texts: List[str] = []
    labels: List[int] = []
    meta: List[Dict[str, str]] = []

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)

        cols = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - cols
        if missing:
            raise ValueError(f"Generated toy CSV missing columns: {sorted(missing)}. Found: {sorted(cols)}")

        for i, row in enumerate(reader, start=1):
            text = (row.get("text") or "").strip()
            if not text:
                raise ValueError(f"Row {i}: empty text")

            label_raw = (row.get("label") or "").strip()
            if label_raw not in {"0", "1"}:
                raise ValueError(f"Row {i}: label must be 0/1, got: {label_raw}")

            texts.append(text)
            labels.append(int(label_raw))

            meta.append({k: (row.get(k) or "").strip() for k in REQUIRED_COLUMNS if k not in {"text", "label"}})

    return texts, np.array(labels, dtype=int), meta

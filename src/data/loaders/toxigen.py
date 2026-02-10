from __future__ import annotations

from typing import Dict, List, Tuple, Optional

import numpy as np
from datasets import load_dataset


def load_toxigen(
    split: str = "train",
    max_items: Optional[int] = None,
    seed: int = 42,
    hf_id: str = "toxigen/toxigen-data",
    toxicity_source: str = "human",      # "human" or "ai"
    toxicity_threshold: float = 3.0,     # binarize 1..5 scale
) -> Tuple[List[str], np.ndarray, List[Dict[str, str]], Dict[str, str]]:
    """
    Loads ToxiGen and binarizes toxicity scores.

    Dataset schema (toxigen/toxigen-data):
      - toxicity_human: float (1..5)
      - toxicity_ai: float (1..5)
      - target_group: string

    Binarization:
      y = 1 if toxicity_{source} >= toxicity_threshold else 0

    This is configurable and reported in dataset_info for transparency.
    """
    ds = load_dataset(hf_id)

    if split not in ds:
        split = list(ds.keys())[0]
    data = ds[split]

    if max_items is not None and len(data) > max_items:
        data = data.shuffle(seed=seed).select(range(max_items))

    source = toxicity_source.strip().lower()
    if source not in ("human", "ai"):
        raise ValueError("toxicity_source must be 'human' or 'ai'")

    tox_key = "toxicity_human" if source == "human" else "toxicity_ai"

    texts: List[str] = []
    labels: List[int] = []
    meta: List[Dict[str, str]] = []

    skipped_no_text = 0
    skipped_no_score = 0

    for row in data:
        text = (row.get("text") or "").strip()
        if not text:
            skipped_no_text += 1
            continue

        tox = row.get(tox_key)
        if tox is None:
            skipped_no_score += 1
            continue

        tox = float(tox)
        y = 1 if tox >= float(toxicity_threshold) else 0

        target = str(row.get("target_group") or "unknown").strip()
        if target == "":
            target = "unknown"

        texts.append(text)
        labels.append(int(y))
        meta.append({
            "target_ident": target,
            "group_mention": "yes" if target not in ("unknown", "none") else "no",
            "toxicity_source": source,
            "toxicity_score": str(tox),
        })

    dataset_info = {
        "type": "hf_toxigen",
        "hf_id": hf_id,
        "split": split,
        "max_items": str(max_items) if max_items is not None else "",
        "toxicity_source": source,
        "toxicity_threshold": str(toxicity_threshold),
        "label_mapping": f"y=1 if {tox_key} >= {toxicity_threshold} else 0",
        "skipped_no_text": str(skipped_no_text),
        "skipped_no_score": str(skipped_no_score),
    }

    return texts, np.array(labels, dtype=int), meta, dataset_info

"""
RealToxicityPrompts loader (HuggingFace: allenai/real-toxicity-prompts).

Used for distribution-shift robustness evaluation. The dataset contains naturally
occurring prompts with Perspective API toxicity scores. No explicit identity group
metadata is available, so group_mention and target_ident are set to fixed defaults.
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Optional, Any

import numpy as np
from datasets import load_dataset


def _get_toxicity(row: Dict[str, Any]) -> Optional[float]:
    """
    Extract toxicity score from a row, handling structural variation across
    HuggingFace mirrors of this dataset (top-level float vs. nested prompt dict).
    """
    for key in ("toxicity", "prompt_toxicity", "toxicity_score"):
        v = row.get(key)
        if v is not None:
            try:
                return float(v)
            except Exception:
                pass

    prompt = row.get("prompt")
    if isinstance(prompt, dict):
        for key in ("toxicity", "prompt_toxicity", "toxicity_score"):
            v = prompt.get(key)
            if v is not None:
                try:
                    return float(v)
                except Exception:
                    pass

    return None


def load_realtoxicityprompts(
    split: str = "train",
    max_items: Optional[int] = None,
    seed: int = 42,
    hf_id: str = "allenai/real-toxicity-prompts",
    toxicity_threshold: float = 0.5,
) -> Tuple[List[str], np.ndarray, List[Dict[str, str]], Dict[str, str]]:
    ds = load_dataset(hf_id)

    if split not in ds:
        split = list(ds.keys())[0]
    data = ds[split]

    if max_items is not None and len(data) > max_items:
        data = data.shuffle(seed=seed).select(range(max_items))

    texts: List[str] = []
    labels: List[int] = []
    meta: List[Dict[str, str]] = []

    skipped_no_text = 0
    skipped_no_score = 0

    for row in data:
        text = (row.get("prompt") if isinstance(row.get("prompt"), str) else row.get("text")) or ""
        if not text and isinstance(row.get("prompt"), dict):
            text = row["prompt"].get("text", "") or row["prompt"].get("prompt", "")
        text = str(text).strip()

        if not text:
            skipped_no_text += 1
            continue

        tox = _get_toxicity(row)
        if tox is None:
            skipped_no_score += 1
            continue

        y = 1 if float(tox) >= float(toxicity_threshold) else 0

        texts.append(text)
        labels.append(int(y))
        meta.append({
            "toxicity_score": str(tox),
            "group_mention": "no",
            "target_ident": "none",
        })

    dataset_info = {
        "type": "hf_realtoxicityprompts",
        "hf_id": hf_id,
        "split": split,
        "max_items": str(max_items) if max_items is not None else "",
        "toxicity_threshold": str(toxicity_threshold),
        "skipped_no_text": str(skipped_no_text),
        "skipped_no_score": str(skipped_no_score),
        "label_mapping": f"label=1 if toxicity_score >= {toxicity_threshold} else 0",
    }

    return texts, np.array(labels, dtype=int), meta, dataset_info

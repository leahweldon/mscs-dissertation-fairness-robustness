"""
HateXplain loader (script-free parquet repos).

Why:
- datasets>=4.0 removed support for dataset loading scripts.
- The original "hatexplain" repo uses a dataset script (hatexplain.py) and will fail.
- We therefore load from a parquet-converted dataset repo by default.

Default dataset repo:
- TomData/hateXplain  (script-free)

Label modes:
- binary: normal=0, offensive/hate=1
- 3class: normal=0, offensive=1, hate=2
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Optional

import numpy as np
from datasets import load_dataset


LABEL_MAP_3CLASS = {
    "normal": 0,
    "offensive": 1,
    "hate": 2,
    "hatespeech": 2,
}

LABEL_MAP_BINARY = {
    "normal": 0,
    "offensive": 1,
    "hate": 1,
    "hatespeech": 1,
}


def _norm_label(x: str) -> str:
    x = str(x).strip().lower()
    # normalize common variants
    if x in ("hatespeech", "hate_speech", "hate-speech"):
        return "hatespeech"
    return x


def _majority_vote(labels: List[str]) -> str:
    """
    Majority vote with tie-break priority: hate/hatespeech > offensive > normal.
    """
    counts: Dict[str, int] = {}
    for l in labels:
        l = _norm_label(l)
        if l not in LABEL_MAP_3CLASS:
            continue
        counts[l] = counts.get(l, 0) + 1

    if not counts:
        return "normal"

    priority = {"hatespeech": 3, "hate": 3, "offensive": 2, "normal": 1}
    best = sorted(counts.items(), key=lambda kv: (kv[1], priority.get(kv[0], 0)), reverse=True)[0][0]
    # collapse "hatespeech" into "hate" for our 3-class mapping
    return "hate" if best == "hatespeech" else best


def load_hatexplain(
    split: str = "test",
    label_mode: str = "binary",
    max_items: Optional[int] = None,
    seed: int = 42,
    hf_id: str = "TomData/hateXplain",
    revision: Optional[str] = None,
) -> Tuple[List[str], np.ndarray, List[Dict[str, str]], Dict[str, str]]:
    """
    Returns:
      texts, y_true, meta, dataset_info
    """
    kwargs = {}
    if revision:
        kwargs["revision"] = revision

    ds = load_dataset(hf_id, **kwargs)

    if split not in ds:
        split = list(ds.keys())[0]

    data = ds[split]
    if max_items is not None and len(data) > max_items:
        data = data.shuffle(seed=seed).select(range(max_items))

    texts: List[str] = []
    labels: List[int] = []
    meta: List[Dict[str, str]] = []

    for row in data:
        # Try common field names used across converted repos
        text = (row.get("text") or row.get("post") or "").strip()
        if not text:
            # Sometimes stored as tokens
            toks = row.get("post_tokens") or []
            if isinstance(toks, list):
                text = " ".join(str(t) for t in toks).strip()

        if not text:
            continue

        # Label field variants seen in converted HateXplain repos
        # Common: "label" as string, or "label_text" etc.
        label_raw = row.get("label")
        label_str = None

        if isinstance(label_raw, str):
            label_str = _norm_label(label_raw)
        elif isinstance(label_raw, int):
            # numeric labels sometimes used; we attempt mapping:
            # 0=hate/hatespeech, 1=normal, 2=offensive (common in some repos)
            # We make this robust by checking any accompanying string label first.
            label_str = None

        # Some repos include annotator label arrays; use majority vote if present
        ann = row.get("annotators")
        ann_labels: List[str] = []
        if isinstance(ann, dict) and "label" in ann and isinstance(ann["label"], list):
            ann_labels = [str(x) for x in ann["label"]]
        if isinstance(ann, list):
            for a in ann:
                if isinstance(a, dict) and "label" in a:
                    ann_labels.append(str(a["label"]))

        if ann_labels:
            maj = _majority_vote(ann_labels)
        elif label_str in ("normal", "offensive", "hate", "hatespeech"):
            maj = "hate" if label_str == "hatespeech" else label_str
        else:
            # Fallback: try "label_text" or "final_label"
            fallback = row.get("label_text") or row.get("final_label") or "normal"
            fallback = _norm_label(fallback)
            maj = "hate" if fallback == "hatespeech" else fallback

        if label_mode == "3class":
            y = LABEL_MAP_3CLASS.get(maj, 0)
        else:
            y = LABEL_MAP_BINARY.get(maj, 0)

        # Targets / victim group field variants
        targets = row.get("targets") or row.get("target") or row.get("target_ident") or []
        if isinstance(targets, list):
            target_str = ",".join(str(t) for t in targets if str(t).strip())
        else:
            target_str = str(targets).strip()

        texts.append(text)
        labels.append(int(y))
        meta.append({
            "label_majority": maj,
            "target_ident": target_str if target_str else "none",
            "group_mention": "yes" if target_str else "no",
        })

    dataset_info = {
        "type": "hf_hatexplain",
        "hf_id": hf_id,
        "revision": revision or "",
        "split": str(split),
        "label_mode": label_mode,
        "max_items": str(max_items) if max_items is not None else "",
        "label_mapping": "binary: normal=0, offensive/hate=1; 3class: normal=0, offensive=1, hate=2",
    }

    return texts, np.array(labels, dtype=int), meta, dataset_info

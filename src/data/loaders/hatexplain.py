"""
HateXplain loader (HuggingFace: TomData/hateXplain).

Supports binary mode (normal=0, offensive/hate=1) and 3-class mode
(normal=0, offensive=1, hate=2). Labels are derived from annotator majority vote.
Identity slices are lexicon-derived from text (not from annotator target fields,
which are inconsistently structured across HuggingFace versions of this dataset).
"""

from __future__ import annotations

import random
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from datasets import load_dataset

from src.data.tagging.identity_tagger import load_lexicon, tag_text


def _majority_vote(labels: Sequence[int]) -> int:
    """
    Majority vote with deterministic tie-break.
    """
    counts = Counter(int(x) for x in labels)
    max_count = max(counts.values())
    winners = [k for k, v in counts.items() if v == max_count]
    return int(sorted(winners)[0])


def _as_str_list(x: Any) -> List[str]:
    """
    Normalize unknown target fields into a clean list of strings.
    """
    if x is None:
        return []
    if isinstance(x, str):
        s = x.strip()
        return [s] if s else []
    if isinstance(x, (list, tuple)):
        out: List[str] = []
        for v in x:
            s = str(v).strip()
            if s:
                out.append(s)
        return out
    s = str(x).strip()
    return [s] if s else []


def _targets_to_field(targets: List[str]) -> Tuple[str, str]:
    """
    Returns (target_ident, group_mention).
    """
    targets = [t for t in targets if t]
    if not targets:
        return "none", "no"
    if len(targets) == 1:
        return targets[0], "yes"
    return "multi:" + "|".join(sorted(set(targets))), "yes"


def _extract_text(row: Dict[str, Any]) -> str:
    """
    Try the obvious text fields first, then fall back to token joins.
    """
    for k in ("text", "post", "post_text", "comment", "comment_text"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()

    tokens = row.get("post_tokens") or row.get("tokens") or row.get("postTokens") or []
    if isinstance(tokens, (list, tuple)) and len(tokens) > 0:
        return " ".join(str(t) for t in tokens).strip()

    return ""


def _extract_labels(row: Dict[str, Any]) -> List[int]:
    """
    Extract per-annotator labels from several possible layouts.

    HateXplain convention (original):
      0=hate, 1=normal, 2=offensive
    """
    # 1) Simple top-level list
    for k in ("labels", "label", "annotator_labels", "annotatorLabel"):
        v = row.get(k)
        if isinstance(v, (list, tuple)) and len(v) > 0:
            out = []
            for x in v:
                try:
                    out.append(int(x))
                except Exception:
                    pass
            if out:
                return out

        # Some parquet dumps store a single int label at top-level
        if v is not None and not isinstance(v, (list, tuple, dict)):
            try:
                return [int(v)]
            except Exception:
                pass

    # 2) Annotators as list[dict]
    ann = row.get("annotators") or row.get("annotations") or row.get("annotator") or []
    if isinstance(ann, list) and len(ann) > 0:
        out = []
        for a in ann:
            if not isinstance(a, dict):
                continue
            if "label" in a and a["label"] is not None:
                try:
                    out.append(int(a["label"]))
                except Exception:
                    pass
        if out:
            return out

    # 3) Annotators as dict-of-lists (common parquet pattern)
    if isinstance(ann, dict):
        lab_list = ann.get("label") or ann.get("labels")
        if isinstance(lab_list, (list, tuple)) and len(lab_list) > 0:
            out = []
            for x in lab_list:
                try:
                    out.append(int(x))
                except Exception:
                    pass
            if out:
                return out

    return []


def _extract_targets(row: Dict[str, Any]) -> List[str]:
    """
    Extract victim/target groups from common layouts.
    """
    # 1) top-level
    for k in ("targets", "target", "target_groups", "target_group", "target_ident"):
        v = row.get(k)
        if v is not None:
            targets = _as_str_list(v)
            if targets:
                return targets

    # 2) annotators list-of-dicts or dict-of-lists
    ann = row.get("annotators") or row.get("annotations") or row.get("annotator") or []
    out: List[str] = []

    if isinstance(ann, list):
        for a in ann:
            if not isinstance(a, dict):
                continue
            out.extend(_as_str_list(a.get("target") or a.get("targets") or a.get("target_group")))
    elif isinstance(ann, dict):
        out.extend(_as_str_list(ann.get("target") or ann.get("targets") or ann.get("target_group")))

    return [t for t in out if t]


def load_hatexplain(
    split: str = "test",
    label_mode: str = "binary",
    max_items: int | None = None,
    seed: int = 42,
    hf_id: str = "TomData/hateXplain",
    revision: str | None = None,
    identity_lexicon_path: str = "src/data/lexicons/identity_terms.yaml",
):
    """
    Load HateXplain and construct:
    - texts
    - binary or 3-class labels
    - metadata including lexicon-derived identity mentions
    """

    if label_mode not in ("binary", "3class"):
        raise ValueError("label_mode must be 'binary' or '3class'")

    ds = load_dataset(hf_id, split=split)

    if max_items is not None:
        random.seed(seed)
        idx = random.sample(range(len(ds)), min(max_items, len(ds)))
        ds = ds.select(idx)

    lex = load_lexicon(identity_lexicon_path)

    texts = []
    labels = []
    meta = []

    for row in ds:
        text = str(row.get("text", "")).strip()
        if not text:
            continue

        majority = row.get("label")
        if majority is None:
            continue

        # HateXplain label scheme:
        # 0 = normal
        # 1 = offensive
        # 2 = hate
        if label_mode == "binary":
            y = 0 if majority == 0 else 1
        else:
            y = int(majority)

        tag = tag_text(text, lex)
        target_ident = tag.target_ident
        group_mention = tag.group_mention

        texts.append(text)
        labels.append(int(y))

        meta.append(
            {
                "label_majority": str(majority),
                "target_ident": target_ident,
                "group_mention": group_mention,
            }
        )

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

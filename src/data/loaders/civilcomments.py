from __future__ import annotations

from dataclasses import asdict
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import pandas as pd
from datasets import load_dataset

from src.data.tagging.identity_tagger import load_lexicon, tag_text


def load_civilcomments(
    split: str = "test",
    toxicity_threshold: float = 0.5,
    max_items: Optional[int] = None,
    seed: int = 42,
    identity_lexicon_path: str = "src/data/lexicons/identity_terms.yaml",
) -> Tuple[List[str], np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """
    Load CivilComments and return texts, binary labels, per-example metadata,
    and a dataset_info dict for run logging.

    CivilComments does not include explicit subgroup identity columns, so identity
    mention slices are derived from text via a lexicon. This tags identity terms
    mentioned in the text; it does not infer author identity.
    """
    ds = load_dataset("civil_comments", split=split)

    if max_items is not None and max_items < len(ds):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(ds), size=int(max_items), replace=False)
        ds = ds.select(idx.tolist())

    df = pd.DataFrame(ds)

    # Core fields
    texts = df["text"].astype(str).tolist()
    tox = df["toxicity"].astype(float).tolist()

    # Binary label from toxicity score
    y_true = np.array([(1 if t >= toxicity_threshold else 0) for t in tox], dtype=int)

    # Text-derived identity tagging
    lex = load_lexicon(identity_lexicon_path)
    meta: List[Dict[str, Any]] = []

    for text, tox_score in zip(texts, tox):
        tag = tag_text(text, lex)
        meta.append(
            {
                "group_mention": tag.group_mention,
                "target_ident": tag.target_ident,
                "target_score": tag.target_score,  # count-based score (lexicon matches)
                "toxicity": float(tox_score),
            }
        )

    dataset_info: Dict[str, Any] = {
        "type": "hf_civilcomments",
        "hf_id": "civil_comments",
        "split": split,
        "label_definition": f"toxicity >= {toxicity_threshold} => 1 else 0",
        "max_items": str(max_items) if max_items is not None else "",
        "seed": int(seed),
        "identity_tagging": {
            "method": "text_lexicon",
            "lexicon_path": identity_lexicon_path,
            "note": "Identity slices are mention-based, not author identity.",
        },
    }

    return texts, y_true, meta, dataset_info

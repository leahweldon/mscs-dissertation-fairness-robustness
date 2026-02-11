from __future__ import annotations

from typing import Dict, Any, List, Tuple, Optional

import numpy as np
from datasets import load_dataset

from src.data.tagging.identity_tagger import load_lexicon, tag_text


def load_civilcomments_wilds(
    split: str = "test",
    max_items: Optional[int] = 6000,
    seed: int = 42,
    identity_lexicon_path: str = "src/data/lexicons/identity_terms.yaml",
) -> Tuple[List[str], np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """
    CivilComments-WILDS benchmark (distribution shift).
    Provides toxicity labels and a group/metadata structure for domain shift evaluation.

    We also attach identity mention slices via lexicon tagging for fairness slices.
    """
    ds = load_dataset("wilds", "civilcomments", split=split)

    if max_items is not None and len(ds) > int(max_items):
        ds = ds.shuffle(seed=seed).select(range(int(max_items)))

    lex = load_lexicon(identity_lexicon_path)

    texts: List[str] = []
    y_true: List[int] = []
    meta: List[Dict[str, Any]] = []

    for row in ds:
        # WILDS uses fields: text, y, metadata (varies)
        text = str(row.get("text", "")).strip()
        if not text:
            continue

        y = int(row.get("y"))
        tag = tag_text(text, lex)

        # metadata may include subgroup or domain info
        md = row.get("metadata", None)

        meta.append(
            {
                "group_mention": tag.group_mention,
                "target_ident": tag.target_ident,
                "target_score": tag.target_score,
                "wilds_metadata": str(md) if md is not None else "",
            }
        )

        texts.append(text)
        y_true.append(y)

    dataset_info: Dict[str, Any] = {
        "type": "hf_civilcomments_wilds",
        "hf_id": "wilds/civilcomments",
        "split": split,
        "max_items": str(max_items) if max_items is not None else "",
        "seed": int(seed),
        "identity_tagging": {"method": "text_lexicon", "lexicon_path": identity_lexicon_path},
    }

    return texts, np.array(y_true, dtype=int), meta, dataset_info

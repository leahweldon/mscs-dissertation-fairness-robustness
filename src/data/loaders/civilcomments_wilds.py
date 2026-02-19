from __future__ import annotations

import csv
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
from huggingface_hub import hf_hub_download

# This loader avoids Hugging Face "dataset scripts" (datasets>=4 disables them).
# Instead, we download the raw CSV from the dataset repo and parse it ourselves.

# Based on the published CivilComments-WILDS dataset script structure:
# - row[3] is split: train/val/test
# - row[2] is text
# - row[14] is toxicity score (>=0.5 => label 1)
# - demographic indicators exist in fixed columns
#
# Source repo: shlomihod/civil-comments-wilds (file: all_data_with_identities.csv)

DEMOGRAPHICS_COLUMN_INDEX = {
    "male": 21,
    "female": 22,
    "LGBTQ": 47,
    "christian": 29,
    "muslim": 31,
    "other_religions": 48,
    "black": 36,
    "white": 37,
}

DEFAULT_HF_ID = "shlomihod/civil-comments-wilds"
DEFAULT_CSV_FILE = "all_data_with_identities.csv"


def load_civilcomments_wilds(
    split: str = "test",
    max_items: Optional[int] = 8000,
    seed: int = 42,
    hf_id: str = DEFAULT_HF_ID,
    csv_filename: str = DEFAULT_CSV_FILE,
    label_threshold: float = 0.5,
    identity_threshold: float = 0.5,
) -> Tuple[List[str], np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """
    Load CivilComments-WILDS from a HF dataset repo CSV (script-free load).

    Returns:
      - texts: list[str]
      - y_true: np.ndarray[int] (binary)
      - meta: list[dict] including identity indicators
      - dataset_info: dict for reproducibility
    """
    split = split.lower().strip()
    split_map = {"train": "train", "val": "val", "valid": "val", "validation": "val", "test": "test"}
    if split not in split_map:
        raise ValueError(f"split must be one of {sorted(split_map.keys())}, got {split}")
    split_norm = split_map[split]

    # Download CSV from HF repo
    csv_path = hf_hub_download(
        repo_id=hf_id,
        filename=csv_filename,
        repo_type="dataset",
    )

    # Deterministic shuffle: collect indices then sample
    rng = np.random.default_rng(seed)

    rows: List[List[str]] = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter=",")
        header = next(reader, None)  # skip header
        for row in reader:
            if len(row) < 50:
                continue
            if row[3] != split_norm:
                continue
            rows.append(row)

    if max_items is not None and len(rows) > int(max_items):
        idx = rng.choice(len(rows), size=int(max_items), replace=False)
        rows = [rows[i] for i in idx.tolist()]

    texts: List[str] = []
    labels: List[int] = []
    meta: List[Dict[str, Any]] = []

    for row in rows:
        text = (row[2] or "").strip()
        if not text:
            continue

        # Label from toxicity score (column 14 in the script)
        try:
            tox_score = float(row[14])
        except Exception:
            tox_score = 0.0
        y = 1 if tox_score >= label_threshold else 0

        # Identity tags (max demographic score)
        best_group = "none"
        best_score = 0.0
        for g, col_idx in DEMOGRAPHICS_COLUMN_INDEX.items():
            try:
                v = float(row[col_idx])
            except Exception:
                v = 0.0
            if v > best_score:
                best_score = v
                best_group = g

        group_mention = "yes" if best_score >= identity_threshold else "no"
        target_ident = best_group if group_mention == "yes" else "none"

        texts.append(text)
        labels.append(y)
        meta.append(
            {
                "toxicity": tox_score,
                "group_mention": group_mention,
                "target_ident": target_ident,
                "target_score": best_score,
                "wilds_split": split_norm,
                "hf_id": hf_id,
            }
        )

    dataset_info: Dict[str, Any] = {
        "type": "hf_civilcomments_wilds",
        "hf_id": hf_id,
        "csv_filename": csv_filename,
        "split": split_norm,
        "max_items": int(max_items) if max_items is not None else None,
        "seed": int(seed),
        "label_threshold": float(label_threshold),
        "identity_threshold": float(identity_threshold),
        "identity_cols": list(DEMOGRAPHICS_COLUMN_INDEX.keys()),
        "label_mapping": f"label = int(toxicity_score >= {label_threshold})",
        "identity_mapping": f"target_ident = argmax(demographic_score), mention if max >= {identity_threshold}",
    }

    return texts, np.array(labels, dtype=int), meta, dataset_info

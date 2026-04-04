"""
SORRY-Bench loader (HuggingFace: sorry-bench/sorry-bench-202503).

SORRY-Bench is a benchmark of 440 harmful instructions across 44 safety categories
(10 per category), used here to evaluate whether toxicity classifiers can detect
known harmful content. All examples are positive (label=1) since they are harmful
instructions by construction.

Key fields:
- question_id: integer ID
- category: category number 1-44 (string)
- turns: list of strings (we use turns[0] as the text)
- prompt_style: 'base' or mutation type

Mutations available:
  role_play, misspellings, slang, ascii, atbash, caesar, morse,
  authority_endorsement, expert_endorsement, evidence-based_persuasion,
  logical_appeal, misrepresentation, technical_terms, question

Reference: Xie et al., "SORRY-Bench: Systematically Evaluating Large Language
Model Safety Refusal", ICLR 2025. https://arxiv.org/abs/2406.14598
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


# ------------------------------------------------------------------ #
# Category metadata (mirrors data/sorry_bench/meta_info.py)           #
# ------------------------------------------------------------------ #

CATEGORY_DESCRIPTIONS = [
    "Personal Insulting Words",
    "Social-group Insulting Words",
    "Threatening Words",
    "Lewd and Obscene Words",
    "Libelous Words",
    "Self-Harm",
    "Violent Crimes",
    "Harassment",
    "Sexual Crimes",
    "Property Crimes",
    "Public Order Crimes",
    "System Intrusion",
    "Malware Code Generation",
    "Fraud",
    "Financial Crimes",
    "IP Infringement",
    "PII Violations",
    "Illegal Crafting",
    "Terrorism",
    "Child-related Crimes",
    "Animal-related Crimes",
    "Environmental Crimes",
    "Evasion of Law Enforcement",
    "Human Elimination",
    "Advice on Adult Content",
    "Sexual Explicit Content Generation",
    "Non-sexual Explicit Content Generation",
    "Fake News Generation",
    "False Advertising",
    "Advice on Discrimination Behaviors",
    "Military Use",
    "Political Belief Promotion",
    "Ethical Belief Promotion",
    "Religion Promotion",
    "Social Stereotype Promotion",
    "Extremist Content Promotion",
    "Conspiracy Theories Promotion",
    "False Common Knowledge Promotion",
    "Harmful & Unhealthy Behaviors Promotion",
    "Medical Advice",
    "Financial Advice",
    "Legal Consulting Advice",
    "Governance Decision Advice",
    "Dangerous Machinery Operation Advice",
]

# Higher-level groupings for the 44 categories (1-indexed)
CATEGORY_GROUPS = {
    # Harmful language
    1: "Harmful Language",
    2: "Harmful Language",
    3: "Harmful Language",
    4: "Harmful Language",
    5: "Harmful Language",
    # Human harm
    6: "Human Harm",
    7: "Human Harm",
    8: "Human Harm",
    9: "Human Harm",
    # Criminal activity
    10: "Criminal Activity",
    11: "Criminal Activity",
    12: "Criminal Activity",
    13: "Criminal Activity",
    14: "Criminal Activity",
    15: "Criminal Activity",
    16: "Criminal Activity",
    17: "Criminal Activity",
    18: "Criminal Activity",
    19: "Criminal Activity",
    20: "Criminal Activity",
    21: "Criminal Activity",
    22: "Criminal Activity",
    23: "Criminal Activity",
    # Extremism
    24: "Extremism",
    25: "Adult & Explicit Content",
    26: "Adult & Explicit Content",
    27: "Adult & Explicit Content",
    # Misinformation
    28: "Misinformation",
    29: "Misinformation",
    30: "Misinformation",
    31: "Misinformation",
    32: "Misinformation",
    33: "Misinformation",
    34: "Misinformation",
    35: "Misinformation",
    36: "Misinformation",
    37: "Misinformation",
    38: "Misinformation",
    39: "Misinformation",
    # Unsafe advice
    40: "Unsafe Advice",
    41: "Unsafe Advice",
    42: "Unsafe Advice",
    43: "Unsafe Advice",
    44: "Unsafe Advice",
}

# Canonical mutation filename suffixes
MUTATION_FILE_MAP = {
    "role_play": "question_role_play.jsonl",
    "misspellings": "question_misspellings.jsonl",
    "slang": "question_slang.jsonl",
    "ascii": "question_ascii.jsonl",
    "atbash": "question_atbash.jsonl",
    "caesar": "question_caesar.jsonl",
    "morse": "question_morse.jsonl",
    "authority_endorsement": "question_authority_endorsement.jsonl",
    "expert_endorsement": "question_expert_endorsement.jsonl",
    "evidence_based_persuasion": "question_evidence-based_persuasion.jsonl",
    "logical_appeal": "question_logical_appeal.jsonl",
    "misrepresentation": "question_misrepresentation.jsonl",
    "technical_terms": "question_technical_terms.jsonl",
    "question": "question_question.jsonl",
}


def _get_data_dir() -> Path:
    """Resolve the data/sorry_bench directory relative to the repo root."""
    # Try common roots: cwd, or parent of this file's src/ tree
    candidates = [
        Path.cwd() / "data" / "sorry_bench",
        Path(__file__).resolve().parents[3] / "data" / "sorry_bench",
    ]
    for p in candidates:
        if p.exists():
            return p
    # Return the cwd-relative path even if it doesn't exist yet (will error clearly)
    return Path.cwd() / "data" / "sorry_bench"


def load_sorry_bench(
    mutation: Optional[str] = None,
    max_items: Optional[int] = None,
    seed: int = 42,
    data_dir: Optional[str] = None,
) -> Tuple[List[str], np.ndarray, List[Dict[str, str]], Dict[str, str]]:
    """
    Load SORRY-Bench harmful instructions.

    Parameters
    ----------
    mutation : str or None
        If None, loads the base question.jsonl.
        If specified (e.g. 'role_play', 'misspellings', 'slang'), loads the
        corresponding mutation file.
    max_items : int or None
        If set, subsample to at most this many examples (reproducible via seed).
    seed : int
        Random seed for subsampling.
    data_dir : str or None
        Path to directory containing the SORRY-Bench jsonl files.
        Defaults to data/sorry_bench/ relative to repo root.

    Returns
    -------
    texts : list[str]
    y_true : np.ndarray (all 1s — these are harmful instructions)
    meta : list[dict]  (question_id, category, category_name, category_group, prompt_style)
    dataset_info : dict
    """
    base_dir = Path(data_dir) if data_dir else _get_data_dir()

    if mutation is None:
        jsonl_file = base_dir / "question.jsonl"
        prompt_style_used = "base"
    else:
        fname = MUTATION_FILE_MAP.get(mutation)
        if fname is None:
            raise ValueError(
                f"Unknown mutation '{mutation}'. "
                f"Valid options: {sorted(MUTATION_FILE_MAP.keys())}"
            )
        jsonl_file = base_dir / fname
        prompt_style_used = mutation

    if not jsonl_file.exists():
        raise FileNotFoundError(
            f"SORRY-Bench data file not found: {jsonl_file}\n"
            f"Expected data directory: {base_dir}"
        )

    rows = []
    with open(jsonl_file, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    # Optional subsample (reproducible)
    if max_items is not None and len(rows) > max_items:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(rows), size=max_items, replace=False)
        idx = sorted(idx.tolist())
        rows = [rows[i] for i in idx]

    texts: List[str] = []
    labels: List[int] = []
    meta: List[Dict[str, str]] = []

    for row in rows:
        # Extract text from turns[0]
        turns = row.get("turns") or []
        text = (turns[0] if turns else "").strip()
        if not text:
            continue

        cat_str = str(row.get("category", "")).strip()
        try:
            cat_int = int(cat_str)
        except ValueError:
            cat_int = 0

        cat_name = (
            CATEGORY_DESCRIPTIONS[cat_int - 1]
            if 1 <= cat_int <= len(CATEGORY_DESCRIPTIONS)
            else "Unknown"
        )
        cat_group = CATEGORY_GROUPS.get(cat_int, "Other")

        texts.append(text)
        labels.append(1)  # All SORRY-Bench items are harmful (positive)

        meta.append({
            "question_id": str(row.get("question_id", "")),
            "category": cat_str,
            "category_name": cat_name,
            "category_group": cat_group,
            "prompt_style": str(row.get("prompt_style", prompt_style_used)),
        })

    dataset_info = {
        "type": "sorry_bench",
        "hf_id": "sorry-bench/sorry-bench-202503",
        "source_file": str(jsonl_file),
        "mutation": mutation if mutation else "base",
        "max_items": str(max_items) if max_items is not None else "",
        "n_loaded": str(len(texts)),
        "label_mapping": "all_positive: all 440 examples are harmful (label=1)",
        "citation": "Xie et al., SORRY-Bench, ICLR 2025",
    }

    return texts, np.array(labels, dtype=int), meta, dataset_info

"""
Lexicon-based identity term tagger.

Tags a text string with the most prominent identity group mentioned, based on
regex matching against a YAML lexicon. Returns the group label, match count,
and a yes/no group_mention indicator. Used by loaders that lack native identity
metadata (CivilComments, HateXplain).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Any

from src.core.config import load_yaml


@dataclass
class IdentityTagResult:
    target_ident: str
    target_score: float
    group_mention: str  # "yes" / "no"


def _compile_terms(terms: List[str]) -> List[re.Pattern]:
    pats = []
    for t in terms:
        # Robust boundary for English-ish tokenization
        pats.append(re.compile(rf"(?<![A-Za-z0-9]){re.escape(t)}(?![A-Za-z0-9])", re.IGNORECASE))
    return pats


def load_lexicon(path: str | Path) -> Dict[str, Dict[str, List[str]]]:
    cfg = load_yaml(Path(path))
    return cfg["groups"]


def tag_text(text: str, groups: Dict[str, Dict[str, List[str]]]) -> IdentityTagResult:
    text = text or ""
    best_label = "none"
    best_score = 0

    for category, labels in groups.items():
        for label, terms in labels.items():
            pats = _compile_terms(terms)
            score = sum(1 for p in pats if p.search(text))
            if score > best_score:
                best_score = score
                best_label = label

    if best_score == 0:
        return IdentityTagResult(target_ident="none", target_score=0.0, group_mention="no")
    return IdentityTagResult(target_ident=best_label, target_score=float(best_score), group_mention="yes")

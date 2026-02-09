from __future__ import annotations

from dataclasses import dataclass
from typing import List
from pathlib import Path
import os


@dataclass(frozen=True)
class TextAttackParaphraseConfig:
    n_variants: int = 2
    pct_words_to_swap: float = 0.15
    transformations_per_example: int = 2


class TextAttackParaphraser:
    """
    TextAttack paraphraser.

    Important:
    TextAttack depends on NLTK corpora (stopwords, punkt, etc).
    To keep this reproducible, we support a repo-local NLTK data directory:
      ./.nltk_data

    Run:
      python scripts/setup_nltk_data.py
    before using this backend (especially on macOS SSL-restricted setups).
    """

    def __init__(self, cfg: TextAttackParaphraseConfig):
        self.cfg = cfg

        # If repo-local NLTK data exists, point NLTK there.
        local = Path(".nltk_data")
        if local.exists():
            os.environ.setdefault("NLTK_DATA", str(local.resolve()))

        # Lazy import so rules/hf_t5 runs never touch TextAttack.
        from textattack.augmentation import EmbeddingAugmenter

        self.augmenter = EmbeddingAugmenter(
            pct_words_to_swap=cfg.pct_words_to_swap,
            transformations_per_example=cfg.transformations_per_example,
        )

    def paraphrase(self, text: str) -> List[str]:
        paras = self.augmenter.augment(text)
        out: List[str] = []
        seen = set()
        for p in paras:
            if p not in seen:
                seen.add(p)
                out.append(p)
            if len(out) >= self.cfg.n_variants:
                break
        return out

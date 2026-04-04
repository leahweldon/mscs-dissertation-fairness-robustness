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
    TextAttack paraphraser using EmbeddingAugmenter.

    Requires NLTK corpora (stopwords, punkt). If a repo-local .nltk_data directory
    exists it is used automatically; otherwise run scripts/setup_nltk_data.py first
    (needed on macOS where SSL restrictions block NLTK's default downloader).
    """

    def __init__(self, cfg: TextAttackParaphraseConfig):
        self.cfg = cfg

        local = Path(".nltk_data")
        if local.exists():
            os.environ.setdefault("NLTK_DATA", str(local.resolve()))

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

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from textattack.augmentation import EmbeddingAugmenter


@dataclass(frozen=True)
class TextAttackParaphraseConfig:
    n_variants: int = 2
    pct_words_to_swap: float = 0.15
    transformations_per_example: int = 2


class TextAttackParaphraser:
    def __init__(self, cfg: TextAttackParaphraseConfig):
        self.cfg = cfg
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

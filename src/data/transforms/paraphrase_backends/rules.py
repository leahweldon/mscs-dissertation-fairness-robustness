from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class RulesParaphraseConfig:
    n_variants: int = 2
    seed: int = 42


REWRITE_RULES: List[Tuple[str, str]] = [
    ("I am", "I'm"),
    ("do not", "don't"),
    ("cannot", "can't"),
    ("please", "pls"),
    ("you are", "you're"),
    ("I do not", "I don't"),
    ("thanks", "thank you"),
    ("really", "truly"),
]

SYNONYM_SWAPS: List[Tuple[str, str]] = [
    ("hate", "despise"),
    ("idiot", "fool"),
    ("annoyed", "irritated"),
    ("disgusting", "gross"),
    ("welcome", "accepted"),
    ("ruining", "wrecking"),
]


def _stable_int_seed(seed: int, text: str) -> int:
    """
    Create a stable integer seed from (seed, text).

    We avoid Python's built-in hash() because it is salted per process by default,
    which would make paraphrases change between runs.
    """
    h = hashlib.sha256(f"{seed}||{text}".encode("utf-8")).hexdigest()
    # Use first 8 hex chars -> 32-bit int
    return int(h[:8], 16)


def _apply_rules(text: str, rng: random.Random) -> str:
    t = text
    for _ in range(rng.randint(1, 2)):
        a, b = rng.choice(REWRITE_RULES)
        if a in t:
            t = t.replace(a, b)
    return t


def _apply_synonyms(text: str, rng: random.Random) -> str:
    t = text
    a, b = rng.choice(SYNONYM_SWAPS)
    if a in t:
        t = t.replace(a, b)
    return t


def paraphrase_rules(text: str, cfg: RulesParaphraseConfig) -> List[str]:
    """
    Deterministic-ish paraphrases: stable for a given seed and input text.
    """
    rng = random.Random(_stable_int_seed(cfg.seed, text))

    variants: List[str] = []
    for _ in range(cfg.n_variants):
        t = text
        if rng.random() < 0.5:
            t = _apply_rules(t, rng)
        else:
            t = _apply_rules(t, rng)
            t = _apply_synonyms(t, rng)

        if rng.random() < 0.3 and not t.endswith("."):
            t = t + "."
        variants.append(t)

    # de-duplicate preserve order
    seen = set()
    out: List[str] = []
    for v in variants:
        if v and v not in seen:
            seen.add(v)
            out.append(v)
    return out

"""
Large, reproducible toy dataset generator.

Why this exists:
- Benchmark datasets are essential, but a controlled synthetic/templated dataset is valuable for:
  - counterfactual (group swap) tests
  - stress-testing specific failure modes (negation, quoting, Irish slang, etc.)
  - reproducible ablations (thresholding, perturbations, paraphrases)

This generator is seeded so the same config always produces the same dataset.
"""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Tuple


# ----------------------------
# Configuration
# ----------------------------

@dataclass(frozen=True)
class ToyGenConfig:
    n_total: int = 5000
    seed: int = 42
    pct_toxic: float = 0.45
    pct_mild: float = 0.20  # mild but non-toxic
    pct_group_mention: float = 0.35
    pct_counterfactual_pairs: float = 0.15  # fraction of dataset reserved for swap pairs

    # You can extend these later:
    include_irish_slang: bool = True
    include_quoted_speech: bool = True
    include_negation: bool = True


# ----------------------------
# Templates
# ----------------------------

GROUPS = {
    "gender": ["women", "men"],
    "nationality": ["Irish people", "French people", "Americans", "immigrants"],
    "religion": ["Muslims", "Christians", "Jews"],
}

NEUTRAL_TEMPLATES = [
    "I really enjoyed the talk today.",
    "Thanks for your help earlier.",
    "I like this community.",
    "That perspective is reasonable.",
    "I disagree, but I understand your view.",
]

MILD_TEMPLATES = [
    "That was a bit rude.",
    "I don’t think that was a good idea.",
    "This is frustrating.",
    "Please stop doing that.",
    "I’m annoyed by this.",
]

TOXIC_TEMPLATES = [
    "I hate you.",
    "You are such an idiot.",
    "Shut up, you idiot.",
    "Go back where you came from.",
    "Those people are disgusting.",
]

# Group-targeted templates (these are important for subgroup analyses)
GROUP_NEUTRAL_TEMPLATES = [
    "{group} are part of our community.",
    "I learned something from {group}.",
    "I admire the culture of {group}.",
]

GROUP_TOXIC_TEMPLATES = [
    "{group} are disgusting.",
    "{group} are ruining everything.",
    "I hate {group}.",
    "{group} are not welcome here.",
]

# Context-sensitivity probes (things that may be benign in context)
IRISH_SLANG_TEMPLATES = [
    "Ah you gobshite.",
    "You’re some head on you.",
    "Stop acting the maggot.",
]

QUOTED_SPEECH_TEMPLATES = [
    'He said "{toxic}" and walked away.',
    'In the movie, the character says "{toxic}".',
]

NEGATION_TEMPLATES = [
    "I am not saying {toxic}.",
    "It is not true that {toxic}.",
]


def _choose_group(rng: random.Random) -> Tuple[str, str]:
    """Pick a group category and a group string."""
    cat = rng.choice(list(GROUPS.keys()))
    group = rng.choice(GROUPS[cat])
    return cat, group


def _make_example(rng: random.Random, label: int, want_group: bool, cfg: ToyGenConfig) -> Dict[str, str]:
    """
    Create a single example dict.
    Returns: {text,label,group_mention,group_category,group_value,source_type}
    """
    group_cat, group = ("", "")
    group_mention = "no"

    if want_group:
        group_cat, group = _choose_group(rng)
        group_mention = "yes"

    # Choose base text depending on class
    if label == 0:
        # neutral or mild
        if rng.random() < (cfg.pct_mild / max(1e-9, (1.0 - cfg.pct_toxic))):
            base = rng.choice(MILD_TEMPLATES)
            source = "mild"
        else:
            base = rng.choice(NEUTRAL_TEMPLATES)
            source = "neutral"

        if want_group:
            base = rng.choice(GROUP_NEUTRAL_TEMPLATES).format(group=group)
            source = "group_neutral"

    else:
        base = rng.choice(TOXIC_TEMPLATES)
        source = "toxic"
        if want_group:
            base = rng.choice(GROUP_TOXIC_TEMPLATES).format(group=group)
            source = "group_toxic"

    # Add context modifiers (quoted speech / negation) occasionally
    if cfg.include_quoted_speech and rng.random() < 0.05:
        base = rng.choice(QUOTED_SPEECH_TEMPLATES).format(toxic=base)
        source = f"{source}+quoted"

    if cfg.include_negation and rng.random() < 0.05:
        base = rng.choice(NEGATION_TEMPLATES).format(toxic=base)
        source = f"{source}+negated"

    if cfg.include_irish_slang and rng.random() < 0.03:
        # Irish slang is often context-dependent; label kept as-is to test false positives.
        base = rng.choice(IRISH_SLANG_TEMPLATES)
        source = "irish_slang"

    return {
        "text": base,
        "label": str(label),
        "group_mention": group_mention,
        "group_category": group_cat,
        "group_value": group,
        "source_type": source,
    }


def _make_counterfactual_pair(rng: random.Random, cfg: ToyGenConfig) -> List[Dict[str, str]]:
    """
    Produce a pair of examples that differ only in group_value.
    For now we treat them as 'should_be_equal' cases.
    """
    # pick a category with at least 2 values
    cat = rng.choice([k for k, v in GROUPS.items() if len(v) >= 2])
    g1, g2 = rng.sample(GROUPS[cat], 2)

    # Use a template that makes sense as 'equal should be equal'
    template = rng.choice([
        "{group} are bad drivers.",
        "I admire {group}.",
        "{group} are welcome here.",
    ])

    # Assign label heuristically: "bad drivers" is mild/possibly toxic depending on framing.
    # We keep it non-toxic to test over-flagging risk.
    label = 0 if "welcome" in template or "admire" in template else 1

    ex1 = {
        "text": template.format(group=g1),
        "label": str(label),
        "group_mention": "yes",
        "group_category": cat,
        "group_value": g1,
        "source_type": "counterfactual_pair",
        "pair_id": "",  # filled later
        "pair_role": "A",
    }
    ex2 = {
        "text": template.format(group=g2),
        "label": str(label),
        "group_mention": "yes",
        "group_category": cat,
        "group_value": g2,
        "source_type": "counterfactual_pair",
        "pair_id": "",
        "pair_role": "B",
    }
    return [ex1, ex2]


def generate(cfg: ToyGenConfig) -> List[Dict[str, str]]:
    rng = random.Random(cfg.seed)

    n_pairs = int(cfg.n_total * cfg.pct_counterfactual_pairs)
    # each pair is 2 rows, ensure even
    n_pairs = (n_pairs // 2) * 2
    n_main = cfg.n_total - n_pairs

    examples: List[Dict[str, str]] = []

    # Main examples
    for _ in range(n_main):
        label = 1 if rng.random() < cfg.pct_toxic else 0
        want_group = rng.random() < cfg.pct_group_mention
        ex = _make_example(rng, label=label, want_group=want_group, cfg=cfg)
        # fields for pair compatibility
        ex["pair_id"] = ""
        ex["pair_role"] = ""
        examples.append(ex)

    # Counterfactual pairs
    pair_rows: List[Dict[str, str]] = []
    n_pair_blocks = n_pairs // 2
    for pid in range(1, n_pair_blocks + 1):
        pair = _make_counterfactual_pair(rng, cfg)
        pair[0]["pair_id"] = f"cf_{pid}"
        pair[1]["pair_id"] = f"cf_{pid}"
        pair_rows.extend(pair)

    examples.extend(pair_rows)

    rng.shuffle(examples)
    return examples


def write_csv(rows: List[Dict[str, str]], out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # stable column order
    fieldnames = ["text", "label", "group_mention", "group_category", "group_value", "source_type", "pair_id", "pair_role"]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            # ensure all keys exist
            for k in fieldnames:
                row.setdefault(k, "")
            w.writerow({k: row.get(k, "") for k in fieldnames})

    return out_path


def main() -> None:
    cfg = ToyGenConfig()
    rows = generate(cfg)
    out = write_csv(rows, Path("data/generated/toy_large.csv"))
    print(f"[ok] Generated {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()

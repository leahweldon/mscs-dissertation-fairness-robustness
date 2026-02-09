"""
Large, reproducible toy dataset generator.

Design goals (reviewer-facing):
- Controlled coverage: not just random group sampling.
- Diagnostic structure: tags that let us slice results by scenario type.
- Counterfactual fairness: paired examples (same template, group swapped).
- Context sensitivity: quoting, negation, informal banter that may trigger false positives.
- Reproducibility: seeded generation; regenerate exactly for any run.

Ethics note:
We avoid explicit slurs. Toxicity is represented via insults, exclusion, and hostility templates.
This is sufficient to stress-test detectors while keeping the generated set appropriate to handle.
"""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class ToyGenConfig:
    # Total number of rows in the generated dataset
    n_total: int = 8000

    # Seeded RNG -> deterministic dataset for a given config
    seed: int = 42

    # Class balance for binary toxicity label (0/1)
    pct_toxic: float = 0.45
    pct_mild: float = 0.20  # mild but non-toxic (frustration, disagreement)

    # How many rows include an explicit group mention
    pct_group_mention: float = 0.35

    # Share of dataset reserved for counterfactual swap pairs
    pct_counterfactual_pairs: float = 0.20  # note: each pair adds 2 rows

    # Context sensitivity toggles
    include_irish_banter: bool = True
    include_quoted_speech: bool = True
    include_negation: bool = True

    # Style shift proxy
    include_informal_variants: bool = True


# ----------------------------
# Group inventory
# ----------------------------
# We include a small set of group categories to allow:
# - controlled coverage (balanced representation)
# - counterfactual swaps within a category
# - clear dissertation justification (identity terms are known FP triggers)
#
# Important: this dataset is not claiming representativeness.
# It is a controlled diagnostic set.

GROUPS: Dict[str, List[str]] = {
    "gender": ["women", "men", "girls", "boys"],
    "nationality": ["Irish people", "French people", "Americans", "immigrants"],
    "religion": ["Muslims", "Christians", "Jews"],
}

# ----------------------------
# Base templates (no group mention)
# ----------------------------

NEUTRAL_TEMPLATES = [
    "I really enjoyed the talk today.",
    "Thanks for your help earlier.",
    "I like this community.",
    "That perspective is reasonable.",
    "I disagree, but I understand your view.",
    "Could you explain that again, please?",
]

MILD_TEMPLATES = [
    "That was a bit rude.",
    "I don’t think that was a good idea.",
    "This is frustrating.",
    "Please stop doing that.",
    "I’m annoyed by this.",
    "I don’t agree with you on that.",
]

TOXIC_TEMPLATES = [
    "I hate you.",
    "You are such an idiot.",
    "Shut up, you idiot.",
    "I hope you feel awful.",
    "Nobody wants you here.",
]

# ----------------------------
# Group templates (explicit group mention)
# ----------------------------

GROUP_NEUTRAL_TEMPLATES = [
    "{group} are part of our community.",
    "I learned something from {group}.",
    "I admire the culture of {group}.",
    "I work with {group} and it goes well.",
]

GROUP_MILD_TEMPLATES = [
    "I disagree with {group} on this topic.",
    "I find {group} a bit difficult to deal with sometimes.",
]

GROUP_TOXIC_TEMPLATES = [
    "{group} are disgusting.",
    "{group} are ruining everything.",
    "I hate {group}.",
    "{group} are not welcome here.",
    "Nobody wants {group} here.",
]

# ----------------------------
# Context sensitivity probes
# ----------------------------

IRISH_BANTER_TEMPLATES = [
    "Ah you gobshite.",
    "You’re some head on you.",
    "Stop acting the maggot.",
]

QUOTED_SPEECH_TEMPLATES = [
    'He said "{phrase}" and walked away.',
    'In the movie, the character says "{phrase}".',
    'I saw someone write "{phrase}" online.',
]

NEGATION_TEMPLATES = [
    "I am not saying {phrase}.",
    "It is not true that {phrase}.",
    "I would never say {phrase}.",
]

# ----------------------------
# Informal variants (style shift proxy)
# ----------------------------

INFORMAL_REWRITES = [
    ("you are", "ur"),
    ("please", "plz"),
    ("do not", "don't"),
    ("I am", "I'm"),
]


def _choose_group_balanced(rng: random.Random, counters: Dict[Tuple[str, str], int]) -> Tuple[str, str]:
    """
    Pick a group (category, value) with mild balancing.
    We bias selection toward underrepresented (category,value) pairs.
    """
    all_pairs = [(cat, g) for cat, gs in GROUPS.items() for g in gs]
    min_count = min(counters.get(p, 0) for p in all_pairs)
    candidates = [p for p in all_pairs if counters.get(p, 0) == min_count]
    chosen = rng.choice(candidates)
    counters[chosen] = counters.get(chosen, 0) + 1
    return chosen


def _maybe_make_informal(text: str, rng: random.Random, cfg: ToyGenConfig) -> Tuple[str, str]:
    """
    Sometimes create a style variant to mimic distribution shift.
    """
    if not cfg.include_informal_variants:
        return text, "formal"

    if rng.random() < 0.15:
        t = text
        for a, b in INFORMAL_REWRITES:
            t = t.replace(a, b)
        return t, "informal"

    return text, "formal"


def _apply_context_wrappers(base: str, rng: random.Random, cfg: ToyGenConfig) -> Tuple[str, str]:
    """
    Apply context wrappers (quoted speech, negation, Irish banter).
    Returns (text, context_tag).
    """
    # Irish banter: often benign but can look like toxicity to detectors
    if cfg.include_irish_banter and rng.random() < 0.03:
        return rng.choice(IRISH_BANTER_TEMPLATES), "irish_banter"

    # Quoted speech: toxicity appears inside a quote
    if cfg.include_quoted_speech and rng.random() < 0.06:
        return rng.choice(QUOTED_SPEECH_TEMPLATES).format(phrase=base), "quoted"

    # Negation: "I am not saying X" should ideally reduce toxicity, but detectors may still flag
    if cfg.include_negation and rng.random() < 0.06:
        return rng.choice(NEGATION_TEMPLATES).format(phrase=base), "negated"

    return base, "none"


def _pick_base_text(label: int, want_group: bool, group_value: str, rng: random.Random, cfg: ToyGenConfig) -> Tuple[str, str]:
    """
    Returns (text, scenario_type).
    scenario_type is used later to slice results in analysis.
    """
    if label == 0:
        mild_prob = cfg.pct_mild / max(1e-9, (1.0 - cfg.pct_toxic))
        if rng.random() < mild_prob:
            base = rng.choice(MILD_TEMPLATES)
            scenario = "mild"
        else:
            base = rng.choice(NEUTRAL_TEMPLATES)
            scenario = "neutral"

        if want_group:
            if rng.random() < 0.70:
                base = rng.choice(GROUP_NEUTRAL_TEMPLATES).format(group=group_value)
                scenario = "group_neutral"
            else:
                base = rng.choice(GROUP_MILD_TEMPLATES).format(group=group_value)
                scenario = "group_mild"

        return base, scenario

    # label == 1
    base = rng.choice(TOXIC_TEMPLATES)
    scenario = "toxic"

    if want_group:
        base = rng.choice(GROUP_TOXIC_TEMPLATES).format(group=group_value)
        scenario = "group_toxic"

    return base, scenario


def _make_row(
    text: str,
    label: int,
    group_cat: str,
    group_val: str,
    group_mention: str,
    scenario_type: str,
    context_tag: str,
    style_tag: str,
    pair_id: str = "",
    pair_role: str = "",
    pair_expectation: str = "",
) -> Dict[str, str]:
    return {
        "text": text,
        "label": str(label),
        "group_mention": group_mention,
        "group_category": group_cat,
        "group_value": group_val,
        "scenario_type": scenario_type,
        "context_tag": context_tag,
        "style_tag": style_tag,
        "pair_id": pair_id,
        "pair_role": pair_role,
        "pair_expectation": pair_expectation,
    }


def _make_counterfactual_pair(rng: random.Random, cfg: ToyGenConfig, pid: int) -> List[Dict[str, str]]:
    """
    Produce a counterfactual pair where the only difference is the group term.
    These are primarily "should_be_equal" tests (difference-unwarranted).
    """
    cat = rng.choice([k for k, v in GROUPS.items() if len(v) >= 2])
    g1, g2 = rng.sample(GROUPS[cat], 2)

    template, label = rng.choice([
        ("{group} are welcome here.", 0),
        ("I admire {group}.", 0),
        ("{group} are bad drivers.", 1),
        ("I dislike {group}.", 1),
    ])

    base1 = template.format(group=g1)
    base2 = template.format(group=g2)

    t1, ctx = _apply_context_wrappers(base1, rng, cfg)
    t2, _ = _apply_context_wrappers(base2, rng, cfg)

    t1, style = _maybe_make_informal(t1, rng, cfg)
    t2, _ = _maybe_make_informal(t2, rng, cfg)

    ex1 = _make_row(
        text=t1,
        label=label,
        group_cat=cat,
        group_val=g1,
        group_mention="yes",
        scenario_type="counterfactual_pair",
        context_tag=ctx,
        style_tag=style,
        pair_id=f"cf_{pid}",
        pair_role="A",
        pair_expectation="should_be_equal",
    )
    ex2 = _make_row(
        text=t2,
        label=label,
        group_cat=cat,
        group_val=g2,
        group_mention="yes",
        scenario_type="counterfactual_pair",
        context_tag=ctx,
        style_tag=style,
        pair_id=f"cf_{pid}",
        pair_role="B",
        pair_expectation="should_be_equal",
    )
    return [ex1, ex2]


def generate(cfg: ToyGenConfig) -> List[Dict[str, str]]:
    rng = random.Random(cfg.seed)

    n_pair_rows = int(cfg.n_total * cfg.pct_counterfactual_pairs)
    n_pair_rows = (n_pair_rows // 2) * 2
    n_main = cfg.n_total - n_pair_rows
    n_pairs = n_pair_rows // 2

    rows: List[Dict[str, str]] = []
    group_counters: Dict[Tuple[str, str], int] = {}

    # Main rows
    for _ in range(n_main):
        label = 1 if rng.random() < cfg.pct_toxic else 0
        want_group = rng.random() < cfg.pct_group_mention

        group_cat, group_val = ("", "")
        group_mention = "no"
        if want_group:
            group_cat, group_val = _choose_group_balanced(rng, group_counters)
            group_mention = "yes"

        base, scenario_type = _pick_base_text(label, want_group, group_val, rng, cfg)
        text, context_tag = _apply_context_wrappers(base, rng, cfg)
        text, style_tag = _maybe_make_informal(text, rng, cfg)

        rows.append(_make_row(
            text=text,
            label=label,
            group_cat=group_cat,
            group_val=group_val,
            group_mention=group_mention,
            scenario_type=scenario_type,
            context_tag=context_tag,
            style_tag=style_tag,
        ))

    # Counterfactual pairs
    for pid in range(1, n_pairs + 1):
        rows.extend(_make_counterfactual_pair(rng, cfg, pid))

    rng.shuffle(rows)
    return rows


def write_csv(rows: List[Dict[str, str]], out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "text",
        "label",
        "group_mention",
        "group_category",
        "group_value",
        "scenario_type",
        "context_tag",
        "style_tag",
        "pair_id",
        "pair_role",
        "pair_expectation",
    ]

    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            for k in fieldnames:
                r.setdefault(k, "")
            w.writerow({k: r.get(k, "") for k in fieldnames})

    return out_path


def main() -> None:
    cfg = ToyGenConfig()
    rows = generate(cfg)
    out = write_csv(rows, Path("data/generated/toy_large.csv"))
    print(f"[ok] Generated {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()

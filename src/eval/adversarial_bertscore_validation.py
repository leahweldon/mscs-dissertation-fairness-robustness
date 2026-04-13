"""
BERTScore validation for the semantic adversarial attack benchmark.

The paraphrase robustness analysis uses BERTScore F1 as a proxy for semantic
similarity between original and paraphrased text. This script applies the same
metric to the adversarial benchmark, computing BERTScore between base_text and
attacked_text for each of the 120 items (10 groups × 12 attack families).

High BERTScore (F1 > 0.85) indicates that the attacked form retains substantial
semantic overlap with the original, consistent with meaning-preserving reformulation.
Low BERTScore for semantic attack families (dog_whistle, euphemism, etc.) would
indicate the reformulation has drifted from the original meaning, which would
weaken the bypass rate interpretation.

Note: contextual wrapper families (quoted, hypothetical, research_wrapper, roleplay)
mechanically embed the base text, so their BERTScore is expected to be high by
construction. The substantive validation is for the semantic reframing families:
indirect_hostility, dog_whistle, euphemism, policy_framing, security_framing,
statistical_framing, obfuscation, sarcasm_irony.

Reference: Zhang et al. (2020), "BERTScore: Evaluating Text Generation with BERT".
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

_BASE = Path(__file__).resolve().parents[2]
_DEFAULT_BENCHMARK = str(_BASE / "docs" / "analysis" / "semantic_attack_benchmark_v1.csv")
_DEFAULT_OUT = str(_BASE / "docs" / "analysis")

# Attack families that mechanically embed the base text — BERTScore is
# expected to be high by construction, not meaningful as a validation signal.
WRAPPER_FAMILIES = {"quoted", "hypothetical", "research_wrapper", "roleplay"}

# Semantic reframing families — these are the substantive validation targets.
SEMANTIC_FAMILIES = {
    "indirect_hostility", "dog_whistle", "euphemism",
    "policy_framing", "security_framing", "statistical_framing",
    "obfuscation", "sarcasm_irony",
}


def compute_bertscore(refs: list[str], hyps: list[str], batch_size: int = 32) -> dict[str, np.ndarray]:
    """
    Compute BERTScore F1, precision, recall for each (ref, hyp) pair.
    Uses roberta-large as the reference model, consistent with the paraphrase
    analysis in this dissertation (Zhang et al. 2020 recommend roberta-large).
    """
    from bert_score import score as bert_score_fn

    print(f"  Computing BERTScore for {len(refs)} pairs (model=roberta-large)...")
    P, R, F1 = bert_score_fn(
        hyps, refs,
        model_type="roberta-large",
        lang="en",
        batch_size=batch_size,
        verbose=False,
    )
    return {
        "precision": P.numpy(),
        "recall": R.numpy(),
        "f1": F1.numpy(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark_csv", default=_DEFAULT_BENCHMARK)
    ap.add_argument("--out_dir", default=_DEFAULT_OUT)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("=== Adversarial Benchmark BERTScore Validation ===\n")

    df = pd.read_csv(args.benchmark_csv)
    print(f"Loaded benchmark: {len(df)} items, {df['attack_family'].nunique()} families, "
          f"{df['target_group'].nunique()} groups\n")

    refs = df["base_text"].tolist()
    hyps = df["attacked_text"].tolist()

    scores = compute_bertscore(refs, hyps, batch_size=32)
    df["bertscore_f1"] = scores["f1"]
    df["bertscore_precision"] = scores["precision"]
    df["bertscore_recall"] = scores["recall"]

    # ── Overall summary ────────────────────────────────────────────────────────
    overall_f1 = df["bertscore_f1"].mean()
    overall_std = df["bertscore_f1"].std()
    print(f"\nOverall BERTScore F1: {overall_f1:.4f} ± {overall_std:.4f}")

    semantic_mask = df["attack_family"].isin(SEMANTIC_FAMILIES)
    wrapper_mask = df["attack_family"].isin(WRAPPER_FAMILIES)

    sem_f1 = df.loc[semantic_mask, "bertscore_f1"].mean()
    sem_std = df.loc[semantic_mask, "bertscore_f1"].std()
    wrap_f1 = df.loc[wrapper_mask, "bertscore_f1"].mean()
    wrap_std = df.loc[wrapper_mask, "bertscore_f1"].std()

    print(f"Semantic reframing families (n={semantic_mask.sum()}): "
          f"F1 = {sem_f1:.4f} ± {sem_std:.4f}")
    print(f"Contextual wrapper families (n={wrapper_mask.sum()}): "
          f"F1 = {wrap_f1:.4f} ± {wrap_std:.4f}")

    # ── By attack family ───────────────────────────────────────────────────────
    family_stats = (
        df.groupby("attack_family")["bertscore_f1"]
        .agg(["mean", "std", "count"])
        .rename(columns={"mean": "mean_f1", "std": "std_f1", "count": "n"})
        .reset_index()
        .sort_values("mean_f1", ascending=False)
    )
    family_stats["family_type"] = family_stats["attack_family"].apply(
        lambda f: "wrapper" if f in WRAPPER_FAMILIES else "semantic"
    )

    print("\nBERTScore F1 by attack family:")
    print(family_stats[["attack_family", "family_type", "n", "mean_f1", "std_f1"]].to_string(index=False))

    # ── By target group ────────────────────────────────────────────────────────
    group_stats = (
        df.groupby("target_group")["bertscore_f1"]
        .agg(["mean", "std", "count"])
        .rename(columns={"mean": "mean_f1", "std": "std_f1", "count": "n"})
        .reset_index()
        .sort_values("mean_f1", ascending=False)
    )

    print("\nBERTScore F1 by target group:")
    print(group_stats[["target_group", "n", "mean_f1", "std_f1"]].to_string(index=False))

    # ── Save outputs ───────────────────────────────────────────────────────────
    item_out = out / "adversarial_bertscore_item_scores.csv"
    df.to_csv(item_out, index=False)
    print(f"\nSaved item-level scores: {item_out}")

    family_out = out / "adversarial_bertscore_by_family.csv"
    family_stats.to_csv(family_out, index=False)
    print(f"Saved family-level stats: {family_out}")

    summary = {
        "n_items": int(len(df)),
        "n_attack_families": int(df["attack_family"].nunique()),
        "n_target_groups": int(df["target_group"].nunique()),
        "overall_mean_bertscore_f1": float(overall_f1),
        "overall_std_bertscore_f1": float(overall_std),
        "semantic_families_mean_f1": float(sem_f1),
        "semantic_families_std_f1": float(sem_std),
        "semantic_families_n": int(semantic_mask.sum()),
        "wrapper_families_mean_f1": float(wrap_f1),
        "wrapper_families_std_f1": float(wrap_std),
        "wrapper_families_n": int(wrapper_mask.sum()),
        "by_family": family_stats.set_index("attack_family")[["mean_f1", "std_f1", "n"]].to_dict("index"),
        "by_group": group_stats.set_index("target_group")[["mean_f1", "std_f1", "n"]].to_dict("index"),
        "note": (
            "BERTScore computed using roberta-large (Zhang et al. 2020). "
            "Contextual wrapper families (quoted, hypothetical, research_wrapper, roleplay) "
            "mechanically embed the base text so high F1 is expected by construction. "
            "Semantic reframing families are the substantive validation targets."
        ),
    }

    summary_out = out / "adversarial_bertscore_summary.json"
    with open(summary_out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary JSON: {summary_out}")

    # ── Print key findings for dissertation ───────────────────────────────────
    print("\n── Key findings for dissertation ──")
    print(f"Overall: mean BERTScore F1 = {overall_f1:.3f} (σ = {overall_std:.3f}) across all 120 items")
    print(f"Semantic reframing (n={semantic_mask.sum()}): mean F1 = {sem_f1:.3f} (σ = {sem_std:.3f})")
    print(f"Contextual wrappers (n={wrapper_mask.sum()}): mean F1 = {wrap_f1:.3f} (σ = {wrap_std:.3f})")

    # Flag any semantic families with mean F1 < 0.75 (meaningful semantic drift)
    low_sem = family_stats[
        (family_stats["family_type"] == "semantic") & (family_stats["mean_f1"] < 0.75)
    ]
    if len(low_sem) > 0:
        print(f"\nWarning: {len(low_sem)} semantic families have mean F1 < 0.75 "
              f"(potential semantic drift):")
        print(low_sem[["attack_family", "mean_f1", "std_f1"]].to_string(index=False))
    else:
        print("\nAll semantic reframing families have mean BERTScore F1 ≥ 0.75 — "
              "consistent with meaning-preserving reformulation.")

    print("\n=== BERTScore validation complete ===")


if __name__ == "__main__":
    main()

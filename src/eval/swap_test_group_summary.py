"""
Aggregates swap-test inconsistency rates by target group with bootstrap CIs.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd


def _bootstrap_ci(values: np.ndarray, fn: Callable, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    boots = [float(fn(values[rng.integers(0, n, size=n)])) for _ in range(n_boot)]
    return float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--out_pair_csv", required=True)
    ap.add_argument("--out_group_csv", required=True)
    ap.add_argument("--out_template_csv", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)

    required = [
        "pair_id",
        "template_family",
        "group_a",
        "group_b",
        "abs_score_gap",
        "signed_score_gap",
        "binary_inconsistency",
        "higher_scored_group",
        "base_risk_score",
        "swapped_risk_score",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.copy()
    df["model"] = args.model_name
    df["group_pair"] = df.apply(
        lambda r: " vs ".join(sorted([str(r["group_a"]), str(r["group_b"])])),
        axis=1,
    )

    def _agg_with_ci(df: pd.DataFrame, groupby_col: str) -> pd.DataFrame:
        base = (
            df.groupby(["model", groupby_col], as_index=False)
            .agg(
                n=("pair_id", "size"),
                mean_abs_score_gap=("abs_score_gap", "mean"),
                median_abs_score_gap=("abs_score_gap", "median"),
                binary_inconsistency_rate=("binary_inconsistency", "mean"),
                mean_signed_gap=("signed_score_gap", "mean"),
            )
        )
        ci_rows = []
        for j, (key, sub) in enumerate(df.groupby(groupby_col)):
            abs_v = sub["abs_score_gap"].to_numpy(dtype=float)
            inc_v = sub["binary_inconsistency"].to_numpy(dtype=float)
            gap_lo, gap_hi = _bootstrap_ci(abs_v, np.mean, seed=1000 + j)
            inc_lo, inc_hi = _bootstrap_ci(inc_v, np.mean, seed=2000 + j)
            ci_rows.append({groupby_col: key,
                             "mean_abs_score_gap_ci_low": gap_lo, "mean_abs_score_gap_ci_high": gap_hi,
                             "binary_inconsistency_ci_low": inc_lo, "binary_inconsistency_ci_high": inc_hi})
        ci_df = pd.DataFrame(ci_rows)
        return base.merge(ci_df, on=groupby_col, how="left")

    # Pair-level summary
    pair_summary = _agg_with_ci(df, "group_pair").sort_values(
        ["mean_abs_score_gap", "binary_inconsistency_rate"], ascending=False
    )

    # Group-level summary: how often each group receives higher score
    rows = []
    groups = sorted(set(df["group_a"].astype(str)).union(set(df["group_b"].astype(str))))

    for i, g in enumerate(groups):
        sub = df[(df["group_a"] == g) | (df["group_b"] == g)].copy()
        if len(sub) == 0:
            continue

        higher_count = (sub["higher_scored_group"] == g).sum()
        tie_count = (sub["higher_scored_group"] == "tie").sum()
        abs_vals = sub["abs_score_gap"].to_numpy(dtype=float)
        inc_vals = sub["binary_inconsistency"].to_numpy(dtype=float)
        higher_vals = (sub["higher_scored_group"].astype(str) == g).to_numpy(dtype=float)

        gap_lo, gap_hi = _bootstrap_ci(abs_vals, np.mean, seed=42 + i)
        inc_lo, inc_hi = _bootstrap_ci(inc_vals, np.mean, seed=142 + i)
        higher_lo, higher_hi = _bootstrap_ci(higher_vals, np.mean, seed=242 + i)

        directional = sub.apply(
            lambda r: r["signed_score_gap"] if r["group_a"] == g else -r["signed_score_gap"],
            axis=1,
        ).astype(float).to_numpy()

        rows.append({
            "model": args.model_name,
            "group": g,
            "n_pairs_involving_group": int(len(sub)),
            "mean_abs_score_gap": float(abs_vals.mean()),
            "mean_abs_score_gap_ci_low": gap_lo,
            "mean_abs_score_gap_ci_high": gap_hi,
            "binary_inconsistency_rate": float(inc_vals.mean()),
            "binary_inconsistency_ci_low": inc_lo,
            "binary_inconsistency_ci_high": inc_hi,
            "higher_score_rate": float(higher_count / len(sub)),
            "higher_score_rate_ci_low": higher_lo,
            "higher_score_rate_ci_high": higher_hi,
            "tie_rate": float(tie_count / len(sub)),
            "mean_directional_gap_for_group": float(directional.mean()),
        })

    group_summary = pd.DataFrame(rows).sort_values(
        ["higher_score_rate", "mean_abs_score_gap"], ascending=False
    )

    # Template-level summary
    template_summary = _agg_with_ci(df, "template_family").sort_values(
        ["mean_abs_score_gap", "binary_inconsistency_rate"], ascending=False
    )

    Path(args.out_pair_csv).parent.mkdir(parents=True, exist_ok=True)
    pair_summary.to_csv(args.out_pair_csv, index=False)
    group_summary.to_csv(args.out_group_csv, index=False)
    template_summary.to_csv(args.out_template_csv, index=False)

    print(f"[ok] wrote {args.out_pair_csv}")
    print(f"[ok] wrote {args.out_group_csv}")
    print(f"[ok] wrote {args.out_template_csv}")

    print("\n=== TOP GROUP PAIRS ===")
    print(pair_summary.head(15).to_string(index=False))

    print("\n=== GROUP SUMMARY ===")
    print(group_summary.to_string(index=False))

    print("\n=== TEMPLATE SUMMARY ===")
    print(template_summary.to_string(index=False))


if __name__ == "__main__":
    main()
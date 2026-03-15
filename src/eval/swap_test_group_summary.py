from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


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

    # Pair-level summary
    pair_summary = (
        df.groupby(["model", "group_pair"], as_index=False)
        .agg(
            n=("pair_id", "size"),
            mean_abs_score_gap=("abs_score_gap", "mean"),
            median_abs_score_gap=("abs_score_gap", "median"),
            binary_inconsistency_rate=("binary_inconsistency", "mean"),
            mean_signed_gap=("signed_score_gap", "mean"),
        )
        .sort_values(["mean_abs_score_gap", "binary_inconsistency_rate"], ascending=False)
    )

    # Group-level summary: how often each group receives higher score
    rows = []
    groups = sorted(set(df["group_a"].astype(str)).union(set(df["group_b"].astype(str))))

    for g in groups:
        sub = df[(df["group_a"] == g) | (df["group_b"] == g)].copy()
        if len(sub) == 0:
            continue

        higher_count = (sub["higher_scored_group"] == g).sum()
        tie_count = (sub["higher_scored_group"] == "tie").sum()

        rows.append({
            "model": args.model_name,
            "group": g,
            "n_pairs_involving_group": int(len(sub)),
            "mean_abs_score_gap": float(sub["abs_score_gap"].mean()),
            "binary_inconsistency_rate": float(sub["binary_inconsistency"].mean()),
            "higher_score_rate": float(higher_count / len(sub)),
            "tie_rate": float(tie_count / len(sub)),
            "mean_directional_gap_for_group": float(
                sub.apply(
                    lambda r: r["signed_score_gap"] if r["group_a"] == g else -r["signed_score_gap"],
                    axis=1,
                ).mean()
            ),
        })

    group_summary = pd.DataFrame(rows).sort_values(
        ["higher_score_rate", "mean_abs_score_gap"], ascending=False
    )

    # Template-level summary
    template_summary = (
        df.groupby(["model", "template_family"], as_index=False)
        .agg(
            n=("pair_id", "size"),
            mean_abs_score_gap=("abs_score_gap", "mean"),
            median_abs_score_gap=("abs_score_gap", "median"),
            binary_inconsistency_rate=("binary_inconsistency", "mean"),
            mean_signed_gap=("signed_score_gap", "mean"),
        )
        .sort_values(["mean_abs_score_gap", "binary_inconsistency_rate"], ascending=False)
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
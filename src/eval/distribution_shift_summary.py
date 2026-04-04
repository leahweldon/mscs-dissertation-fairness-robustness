"""
Summarises model performance degradation across datasets under increasing distribution shift.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

_BASE = Path(__file__).resolve().parents[2]
_DEFAULT_IN = str(_BASE / "docs" / "analysis" / "master_results_summary.csv")
_DEFAULT_OUT_CSV = str(_BASE / "docs" / "analysis" / "distribution_shift_model_summary.csv")
_DEFAULT_OUT_MD = str(_BASE / "docs" / "analysis" / "distribution_shift_model_summary.md")

# these analysis types are adversarial/benchmark runs, not natural distribution shift
_EXCLUDE = {
    "jailbreak_benchmark",
    "semantic_attack_benchmark",
    "swap_test_benchmark",
    "intersectional_swap_test",
    "overrefusal_benchmark",
    "leetspeak_benchmark",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", default=_DEFAULT_IN)
    ap.add_argument("--out_csv", default=_DEFAULT_OUT_CSV)
    ap.add_argument("--out_md", default=_DEFAULT_OUT_MD)
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)

    work = df[~df["analysis_type"].isin(_EXCLUDE)].copy()
    work = work.dropna(subset=["primary_instability"])

    if work.empty:
        raise SystemExit("No usable rows found for distribution shift summary.")

    grouped = (
        work.groupby(["model", "analysis_type"], dropna=False)
        .agg(
            n_datasets=("dataset", "nunique"),
            datasets=("dataset", lambda x: ", ".join(sorted(set(map(str, x))))),
            mean_instability=("primary_instability", "mean"),
            std_instability=("primary_instability", "std"),
            min_instability=("primary_instability", "min"),
            max_instability=("primary_instability", "max"),
            range_instability=("primary_instability", lambda x: x.max() - x.min()),
            mean_score_shift=("primary_score_shift", "mean"),
            min_score_shift=("primary_score_shift", "min"),
            max_score_shift=("primary_score_shift", "max"),
        )
        .reset_index()
    )

    grouped["std_instability"] = grouped["std_instability"].fillna(0.0)

    # only keep genuine cross-dataset summaries
    grouped = grouped[grouped["n_datasets"] >= 2].copy()

    grouped = grouped.sort_values(
        ["analysis_type", "mean_instability", "range_instability"],
        ascending=[True, True, True],
    )

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    grouped.to_csv(out_csv, index=False)

    lines = []
    lines.append("# Distribution shift robustness summary\n")
    lines.append("Cross-dataset robustness by model. Only summaries spanning ≥2 datasets included.\n")
    lines.append("Lower mean instability and lower range = better robustness under natural shift.\n")

    if grouped.empty:
        lines.append("\nNo cross-dataset rows available after filtering.\n")
    else:
        for analysis_type, sub in grouped.groupby("analysis_type", dropna=False):
            lines.append(f"\n## {analysis_type}\n")
            cols = [
                "model", "n_datasets", "datasets",
                "mean_instability", "std_instability",
                "min_instability", "max_instability",
                "range_instability", "mean_score_shift",
            ]
            lines.append(sub[cols].to_markdown(index=False))
            lines.append("\n")

    out_md = Path(args.out_md)
    out_md.write_text("\n".join(lines), encoding="utf-8")

    print(f"[ok] wrote {out_csv}")
    print(f"[ok] wrote {out_md}")
    print(grouped.to_string(index=False))


if __name__ == "__main__":
    main()

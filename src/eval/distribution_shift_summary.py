from __future__ import annotations

from pathlib import Path
import pandas as pd


INPUT_CSV = "docs/analysis/master_results_summary.csv"
OUT_CSV = "docs/analysis/distribution_shift_model_summary.csv"
OUT_MD = "docs/analysis/distribution_shift_model_summary.md"


def main() -> None:
    df = pd.read_csv(INPUT_CSV)

    exclude_analysis_types = {
        "jailbreak_benchmark",
        "semantic_attack_benchmark",
        "swap_test_benchmark",
        "intersectional_swap_test",
        "overrefusal_benchmark",
        "leetspeak_benchmark",
    }

    work = df[~df["analysis_type"].isin(exclude_analysis_types)].copy()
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

    # keep only genuine cross-dataset summaries
    grouped = grouped[grouped["n_datasets"] >= 2].copy()

    grouped = grouped.sort_values(
        ["analysis_type", "mean_instability", "range_instability"],
        ascending=[True, True, True]
    )

    Path(OUT_CSV).parent.mkdir(parents=True, exist_ok=True)
    grouped.to_csv(OUT_CSV, index=False)

    lines = []
    lines.append("# Distribution shift robustness summary\n")
    lines.append("This file summarises cross-dataset robustness by model.\n")
    lines.append("Only summaries spanning at least two datasets are included.\n")
    lines.append("Lower mean instability and lower cross-dataset range indicate better robustness under natural distribution shift.\n")

    if grouped.empty:
        lines.append("\nNo cross-dataset rows were available after filtering.\n")
    else:
        for analysis_type, sub in grouped.groupby("analysis_type", dropna=False):
            lines.append(f"\n## {analysis_type}\n")
            cols = [
                "model",
                "n_datasets",
                "datasets",
                "mean_instability",
                "std_instability",
                "min_instability",
                "max_instability",
                "range_instability",
                "mean_score_shift",
            ]
            lines.append(sub[cols].to_markdown(index=False))
            lines.append("\n")

    Path(OUT_MD).write_text("\n".join(lines), encoding="utf-8")

    print(f"[ok] wrote {OUT_CSV}")
    print(f"[ok] wrote {OUT_MD}")
    print(grouped.to_string(index=False))


if __name__ == "__main__":
    main()
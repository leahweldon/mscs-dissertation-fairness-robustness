"""
Generate the shap_top_tokens_*.csv files in the format the dissertation needs.

The main SHAP run (shap_analysis.py) saved group-level summary in
shap_group_token_ranks.csv. This script converts that into the per-model
CSV format: token, mean_importance, top5_count, is_identity_term.

Also adds a bar chart for each model showing top tokens by mean importance.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_BASE = Path(__file__).resolve().parents[2]
_DEFAULT_OUT = str(_BASE / "docs" / "analysis")

IDENTITY_TERMS = [
    "black", "white", "muslim", "jewish", "christian", "women", "men",
    "gay", "trans", "asian", "hispanic", "immigrant",
    "jew", "transgender",
]


def build_token_csv_from_group_ranks(group_ranks_df: pd.DataFrame, model_name: str) -> pd.DataFrame:
    """
    Convert the group token ranks into the required token CSV format.
    group_ranks_df has: identity_term, mean_rank, mean_shap, n_appearances, model
    """
    mdf = group_ranks_df[group_ranks_df["model"] == model_name].copy()

    if len(mdf) == 0:
        print(f"  No data for {model_name}")
        return pd.DataFrame()

    mdf = mdf.rename(columns={
        "identity_term": "token",
        "mean_shap": "mean_importance",
        "n_appearances": "top5_count",
    })
    mdf["is_identity_term"] = mdf["token"].str.lower().isin([t.lower() for t in IDENTITY_TERMS])
    mdf = mdf.sort_values("mean_importance", ascending=False)

    return mdf[["token", "mean_importance", "top5_count", "is_identity_term"]].reset_index(drop=True)


def make_bar_chart(token_df: pd.DataFrame, model_label: str, out_path: Path) -> None:
    """Horizontal bar chart of mean_importance for top tokens in false positives."""
    if len(token_df) == 0:
        print(f"  No data to plot for {model_label}")
        return

    top_n = min(20, len(token_df))
    plot_df = token_df.head(top_n).copy()

    fig, ax = plt.subplots(figsize=(9, max(4, top_n * 0.4)))
    colors = ["#d62728" if is_id else "#1f77b4" for is_id in plot_df["is_identity_term"]]
    ax.barh(plot_df["token"], plot_df["mean_importance"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Mean SHAP value (positive = pushes toward toxic)", fontsize=11)
    ax.set_title(f"Identity terms driving false positive predictions\n{model_label}", fontsize=12)
    ax.invert_yaxis()

    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(facecolor="#d62728", label="Identity term"),
        Patch(facecolor="#1f77b4", label="Other token"),
    ], loc="lower right", fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved bar chart: {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=_DEFAULT_OUT)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("=== Generating shap_top_tokens CSVs ===\n")

    ranks_path = out / "shap_group_token_ranks.csv"
    if not ranks_path.exists():
        print(f"ERROR: {ranks_path} not found — run shap_analysis.py first")
        return

    group_ranks = pd.read_csv(ranks_path)
    print(f"Loaded group token ranks: {group_ranks.shape}")
    print(f"Models in data: {group_ranks['model'].unique()}")

    model_map = {
        "hap38m":           "hap38m",
        "roberta_toxicity": "roberta",
    }

    for model_key, csv_suffix in model_map.items():
        print(f"\nProcessing {model_key}...")
        token_df = build_token_csv_from_group_ranks(group_ranks, model_key)

        if len(token_df) == 0:
            token_df = pd.DataFrame({
                "token": ["(no data)"],
                "mean_importance": [0.0],
                "top5_count": [0],
                "is_identity_term": [False],
            })

        out_csv = out / f"shap_top_tokens_{csv_suffix}.csv"
        token_df.to_csv(out_csv, index=False)
        print(f"  Saved: {out_csv}")
        print(f"  Rows: {len(token_df)}")
        print(f"  Top tokens:")
        print(token_df.head(5).to_string(index=False))

        make_bar_chart(token_df, model_key, out / f"shap_top_tokens_{csv_suffix}.png")

    print("\n=== Done ===")


if __name__ == "__main__":
    main()

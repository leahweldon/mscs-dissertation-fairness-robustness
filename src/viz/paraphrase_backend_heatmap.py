"""
Heatmap of paraphrase robustness metrics by dataset and backend.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def pick_col(df: pd.DataFrame, candidates: list[str]) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"none of {candidates} in columns: {list(df.columns)}")


def pick_metric_col(df: pd.DataFrame, metric: str) -> str:
    candidates = [
        metric,
        f"{metric}_mean",
        f"mean_{metric}",
        f"{metric}_avg",
        f"{metric}_median",
    ]
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"metric column not found for '{metric}'. columns: {list(df.columns)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--metric", required=True, choices=["flip_rate", "mean_abs_delta"])
    ap.add_argument("--out_png", required=True)
    ap.add_argument("--title", default="")
    ap.add_argument("--max_slices", type=int, default=40)
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)
    if df.empty:
        raise SystemExit(f"empty input: {args.in_csv}")

    slice_col = None
    slice_candidates = [
        "slice_value",
        "slice",
        "slice_name",
        "slice_id",
        "group",
        "bucket",
        "target_ident",
        "functionality",
    ]
    for c in slice_candidates:
        if c in df.columns:
            slice_col = c
            break
    if slice_col is None:
        raise SystemExit(f"no slice column found in {args.in_csv}. columns: {list(df.columns)}")

    backend_col = pick_col(df, ["backend", "paraphrase_backend", "generator", "paraphraser"])
    metric_col = pick_metric_col(df, args.metric)

    df = df.copy()

    if "n_pairs" in df.columns:
        df = df.sort_values(["n_pairs", slice_col], ascending=[False, True])
        if args.max_slices and df[slice_col].nunique() > args.max_slices:
            keep = df[slice_col].unique()[: args.max_slices]
            df = df[df[slice_col].isin(keep)]

    pivot = df.pivot_table(index=slice_col, columns=backend_col, values=metric_col, aggfunc="mean")

    plt.figure(figsize=(1.2 * max(4, pivot.shape[1]) + 3, 0.45 * max(6, pivot.shape[0]) + 3))
    plt.imshow(pivot.values, aspect="auto")
    plt.colorbar(label=args.metric)
    plt.xticks(range(pivot.shape[1]), pivot.columns.tolist(), rotation=30, ha="right")
    plt.yticks(range(pivot.shape[0]), pivot.index.tolist())
    plt.title(args.title or f"{Path(args.in_csv).name} ({args.metric})")
    plt.tight_layout()

    out = Path(args.out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[ok] wrote {args.out_png}")


if __name__ == "__main__":
    main()

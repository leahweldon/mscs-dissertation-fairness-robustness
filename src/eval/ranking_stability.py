"""
Computes Spearman rank correlations across datasets to assess model ranking stability.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Dict

import pandas as pd
import numpy as np

_BASE = Path(__file__).resolve().parents[2]
_DEFAULT_SUMMARY = str(_BASE / "docs" / "analysis" / "cross_dataset_summary.csv")
_DEFAULT_OUT = str(_BASE / "docs" / "analysis" / "ranking_stability.csv")


def spearman_rank_corr(a: List[int], b: List[int]) -> float:
    """
    Spearman correlation for ranks (no scipy dependency).
    """
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    if len(a) < 2:
        return float("nan")
    a = (a - a.mean()) / (a.std() + 1e-12)
    b = (b - b.mean()) / (b.std() + 1e-12)
    return float(np.mean(a * b))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary_csv", default=_DEFAULT_SUMMARY)
    ap.add_argument("--metric", choices=["f1_macro", "fnr"], default="f1_macro")
    ap.add_argument("--out_csv", default=_DEFAULT_OUT)
    args = ap.parse_args()

    df = pd.read_csv(args.summary_csv)

    metric = args.metric
    ascending = True if metric == "fnr" else False  # fnr: lower better; f1: higher better

    # pivot: dataset -> model -> metric
    pivot = df.pivot_table(index="dataset_id", columns="model", values=metric, aggfunc="mean")

    # compute ranks within each dataset
    ranks = pivot.rank(axis=1, method="average", ascending=ascending)

    # correlation matrix across datasets (Spearman across models)
    datasets = list(ranks.index)
    corr = pd.DataFrame(index=datasets, columns=datasets, dtype=float)

    for d1 in datasets:
        for d2 in datasets:
            r1 = ranks.loc[d1].dropna()
            r2 = ranks.loc[d2].dropna()
            common = r1.index.intersection(r2.index)
            if len(common) < 2:
                corr.loc[d1, d2] = np.nan
            else:
                corr.loc[d1, d2] = spearman_rank_corr(r1[common].tolist(), r2[common].tolist())

    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    corr.to_csv(out)
    print(f"[ok] Wrote: {out}")
    print("[info] Datasets compared:", datasets)

if __name__ == "__main__":
    main()


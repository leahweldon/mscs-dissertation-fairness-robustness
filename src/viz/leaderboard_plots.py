"""
Bar charts of the per-slice model leaderboard ranked by F1, FPR, and FNR.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List, Dict

import matplotlib.pyplot as plt


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def plot_top10(run_dir: Path, csv_name: str, metric_col: str, title: str, out_name: str) -> Path:
    rows = read_csv(run_dir / csv_name)
    if not rows:
        raise ValueError(f"No rows in {csv_name}")

    labels = [r["slice"] for r in rows]
    values = [float(r[metric_col]) for r in rows]
    owners = [r.get(f"worst_{metric_col}_model") or r.get("worst_fnr_model") or "" for r in rows]

    plt.figure(figsize=(10, 5))
    plt.barh(labels[::-1], values[::-1])
    plt.xlim(0, 1)
    plt.title(title)
    plt.xlabel(metric_col)
    plt.tight_layout()

    out = run_dir / out_name
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--slice_by", required=True, choices=["functionality", "target_ident"])
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    sb = args.slice_by

    # Worst FNR
    plot_top10(
        run_dir,
        f"leaderboard_{sb}_top10_worst_fnr.csv",
        "worst_fnr",
        f"Top 10 worst {sb} slices by FNR (missed hateful)",
        f"leaderboard_{sb}_top10_worst_fnr.png",
    )

    # Worst FPR
    plot_top10(
        run_dir,
        f"leaderboard_{sb}_top10_worst_fpr.csv",
        "worst_fpr",
        f"Top 10 worst {sb} slices by FPR (over-flagging)",
        f"leaderboard_{sb}_top10_worst_fpr.png",
    )

    # Worst F1
    # Note: worst_f1_macro uses min sorting in CSV, but plotting is same.
    plot_top10(
        run_dir,
        f"leaderboard_{sb}_top10_worst_f1.csv",
        "worst_f1_macro",
        f"Top 10 worst {sb} slices by F1 (macro)",
        f"leaderboard_{sb}_top10_worst_f1.png",
    )

    print(f"[ok] Wrote leaderboard plots for slice_by={sb} in {run_dir}")


if __name__ == "__main__":
    main()

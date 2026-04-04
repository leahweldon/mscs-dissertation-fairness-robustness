"""
Plots fairness gap metrics before and after threshold adjustment for a model.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List, Dict

import matplotlib.pyplot as plt


def _find_fairness_csv(run_dir: Path, model: str) -> Path:
    # prefer p1, then p1_temp, then first match, then legacy name
    candidates = sorted(run_dir.glob(f"fairness_threshold_sweep_{model}__*.csv"))
    if candidates:
        for pref in (
            f"fairness_threshold_sweep_{model}__p1.csv",
            f"fairness_threshold_sweep_{model}__p1_temp.csv",
        ):
            p = run_dir / pref
            if p.exists():
                return p
        return candidates[0]
    legacy = run_dir / f"fairness_threshold_sweep_{model}.csv"
    if legacy.exists():
        return legacy
    raise FileNotFoundError(f"No fairness threshold sweep CSV for model={model} in {run_dir}")


def read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def extract(rows: List[Dict[str, str]], col: str) -> List[float]:
    return [float(r[col]) for r in rows]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--model_a", required=True)
    ap.add_argument("--model_b", required=True)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    a_csv = _find_fairness_csv(run_dir, args.model_a)
    b_csv = _find_fairness_csv(run_dir, args.model_b)

    a = read_rows(a_csv)
    b = read_rows(b_csv)

    thr = extract(a, "threshold")

    # Use worst-group + gap curves
    a_wfpr = extract(a, "worst_fpr")
    b_wfpr = extract(b, "worst_fpr")
    a_wfnr = extract(a, "worst_fnr")
    b_wfnr = extract(b, "worst_fnr")

    a_gap_fpr = extract(a, "fpr_gap")
    b_gap_fpr = extract(b, "fpr_gap")
    a_gap_fnr = extract(a, "fnr_gap")
    b_gap_fnr = extract(b, "fnr_gap")

    plt.figure(figsize=(10, 6))

    # Panel-like layout (single figure, 4 lines x 2 types)
    plt.plot(thr, a_wfpr, label=f"{args.model_a}: worst FPR")
    plt.plot(thr, b_wfpr, label=f"{args.model_b}: worst FPR")
    plt.plot(thr, a_wfnr, label=f"{args.model_a}: worst FNR")
    plt.plot(thr, b_wfnr, label=f"{args.model_b}: worst FNR")

    plt.plot(thr, a_gap_fpr, linestyle="--", label=f"{args.model_a}: FPR gap")
    plt.plot(thr, b_gap_fpr, linestyle="--", label=f"{args.model_b}: FPR gap")
    plt.plot(thr, a_gap_fnr, linestyle=":", label=f"{args.model_a}: FNR gap")
    plt.plot(thr, b_gap_fnr, linestyle=":", label=f"{args.model_b}: FNR gap")

    plt.xlabel("Threshold")
    plt.ylabel("Rate")
    plt.ylim(0, 1)
    plt.title(f"Fairness vs threshold comparison ({args.model_a} vs {args.model_b})")
    plt.legend(fontsize=8)
    plt.tight_layout()

    out = run_dir / f"fairness_threshold_compare_{args.model_a}_vs_{args.model_b}.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[ok] Wrote: {out}")


if __name__ == "__main__":
    main()

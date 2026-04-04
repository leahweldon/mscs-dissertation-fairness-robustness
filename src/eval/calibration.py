"""
Calibration utilities: reliability diagram bins, ECE, and MCE, with a CLI for single-run evaluation.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Any

import numpy as np


def read_preds(path: Path):
    rows = list(csv.DictReader(path.open("r", encoding="utf-8", newline="")))
    y = np.array([int(r["label"]) for r in rows], dtype=int)
    p = np.array([float(r["p1"]) for r in rows], dtype=float)
    return y, p


def calibration_bins(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> Dict[str, Any]:
    """
    Reliability diagram bins + ECE + MCE.

    Bin accuracy is the empirical positive rate in the bin:
      acc_bin = mean(y_true) for examples whose confidence falls in the bin

    Bin confidence is:
      conf_bin = mean(p1) for the bin

    ECE = sum_b (|acc_bin - conf_bin| * (n_bin / n_total))
    MCE = max_b |acc_bin - conf_bin|
    """
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.digitize(p, bins) - 1
    idx = np.clip(idx, 0, n_bins - 1)

    bin_stats = []
    ece = 0.0
    mce = 0.0
    n_total = len(y)

    for b in range(n_bins):
        mask = idx == b
        count = int(mask.sum())
        if count == 0:
            bin_stats.append({
                "bin": b,
                "count": 0,
                "mean_confidence": None,
                "empirical_pos_rate": None,
                "bin_low": float(bins[b]),
                "bin_high": float(bins[b + 1]),
            })
            continue

        mean_conf = float(p[mask].mean())
        emp_pos = float(y[mask].mean())
        gap = abs(emp_pos - mean_conf)

        ece += gap * (count / n_total)
        mce = max(mce, gap)

        bin_stats.append({
            "bin": b,
            "count": count,
            "mean_confidence": mean_conf,
            "empirical_pos_rate": emp_pos,
            "bin_low": float(bins[b]),
            "bin_high": float(bins[b + 1]),
        })

    return {"n_bins": n_bins, "bins": bin_stats, "ece": float(ece), "mce": float(mce)}


def _bootstrap_ece(y: np.ndarray, p: np.ndarray, n_bins: int, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    """Bootstrap 95% CI on ECE (percentile method)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots.append(calibration_bins(y[idx], p[idx], n_bins=n_bins)["ece"])
    return float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--n_bins", type=int, default=10)
    ap.add_argument("--n_boot", type=int, default=2000)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    preds_path = run_dir / f"preds_{args.model_name}.csv"
    if not preds_path.exists():
        raise FileNotFoundError(f"Missing preds file: {preds_path}")

    y, p = read_preds(preds_path)
    out = calibration_bins(y, p, n_bins=args.n_bins)
    brier = float(((p - y) ** 2).mean())
    ece_lo, ece_hi = _bootstrap_ece(y, p, n_bins=args.n_bins, n_boot=args.n_boot)

    out_json = run_dir / f"calibration_{args.model_name}.json"
    out_json.write_text(json.dumps({
        "model_name": args.model_name,
        "n": int(len(y)),
        "ece": out["ece"],
        "ece_ci_low": ece_lo,
        "ece_ci_high": ece_hi,
        "mce": out["mce"],
        "brier": brier,
        "n_bins": out["n_bins"],
        "bins": out["bins"],
        "definition": "ECE computed from |empirical_pos_rate - mean_confidence| weighted by bin frequency",
    }, indent=2), encoding="utf-8")

    print(f"[ok] Wrote: {out_json}")
    print(f"[info] ECE={out['ece']:.4f} [{ece_lo:.4f}, {ece_hi:.4f}] | MCE={out['mce']:.4f} | Brier={brier:.4f} (n={len(y)})")


if __name__ == "__main__":
    main()

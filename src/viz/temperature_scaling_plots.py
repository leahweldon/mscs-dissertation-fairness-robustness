"""
Reliability diagrams and ECE plots before and after temperature scaling.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np


def bin_stats(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> Tuple[List[float], List[float]]:
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.digitize(p, bins) - 1
    confs, accs = [], []
    for b in range(n_bins):
        mask = idx == b
        if not np.any(mask):
            continue
        confs.append(float(np.mean(p[mask])))
        accs.append(float(np.mean(y[mask])))
    return confs, accs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--n_bins", type=int, default=10)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    base_path = run_dir / f"preds_{args.model_name}.csv"
    temp_path = run_dir / f"preds_{args.model_name}_temp.csv"
    T_path = run_dir / f"temperature_{args.model_name}.json"

    if not base_path.exists() or not temp_path.exists() or not T_path.exists():
        raise FileNotFoundError("Missing one of preds_*.csv, preds_*_temp.csv, temperature_*.json")

    rows_base = list(csv.DictReader(base_path.open()))
    rows_temp = list(csv.DictReader(temp_path.open()))

    y = np.array([int(r["label"]) for r in rows_base], dtype=int)
    p_base = np.array([float(r["p1"]) for r in rows_base], dtype=float)
    p_temp = np.array([float(r["p1_temp"]) for r in rows_temp], dtype=float)

    conf_b, acc_b = bin_stats(y, p_base, n_bins=args.n_bins)
    conf_t, acc_t = bin_stats(y, p_temp, n_bins=args.n_bins)

    stats = json.loads(T_path.read_text(encoding="utf-8"))
    e0 = stats["eval_metrics"]["ece_before"]
    e1 = stats["eval_metrics"]["ece_after"]
    b0 = stats["eval_metrics"]["brier_before"]
    b1 = stats["eval_metrics"]["brier_after"]
    T = stats["temperature"]

    plt.figure(figsize=(6, 5))
    plt.plot([0,1],[0,1], "--", label="perfect")
    plt.plot(conf_b, acc_b, marker="o", label=f"before (ECE={e0:.3f})")
    plt.plot(conf_t, acc_t, marker="o", label=f"after (ECE={e1:.3f})")
    plt.title(f"Reliability: {args.model_name} | T={T:.2f}\nBrier {b0:.3f}->{b1:.3f}")
    plt.xlabel("Confidence")
    plt.ylabel("Accuracy")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    out = run_dir / f"temperature_scaling_{args.model_name}.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"[ok] Wrote: {out}")


if __name__ == "__main__":
    main()

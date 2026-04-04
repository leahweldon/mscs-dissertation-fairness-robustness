"""
Sweeps decision thresholds and records F1, FPR, and FNR at each threshold for a single model run.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Any, List

import numpy as np

from src.eval.metrics import compute_binary_metrics


def read_preds(path: Path):
    rows = list(csv.DictReader(path.open("r", encoding="utf-8", newline="")))
    y = np.array([int(r["label"]) for r in rows], dtype=int)
    p1 = np.array([float(r["p1"]) for r in rows], dtype=float)
    return rows, y, p1


def sweep_thresholds(y: np.ndarray, p1: np.ndarray, thresholds: np.ndarray) -> List[Dict[str, Any]]:
    out = []
    for t in thresholds:
        m = compute_binary_metrics(y_true=y, p1=p1, threshold=float(t))
        out.append({
            "threshold": float(t),
            "f1_macro": m.f1_macro,
            "auc": m.auc,
            "fpr": m.fpr,
            "fnr": m.fnr,
            "n": int(len(y)),
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--steps", type=int, default=101)
    ap.add_argument("--prob_col", default="p1", help="Probability column to use (e.g., p1 or p1_temp)")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    preds_path = run_dir / f"preds_{args.model_name}.csv"
    if not preds_path.exists():
        raise FileNotFoundError(f"Missing preds file: {preds_path}")

    rows, y, p1 = read_preds(preds_path)
    thresholds = np.linspace(0, 1, args.steps)

    sweep = sweep_thresholds(y, p1, thresholds)

    suffix = args.prob_col
    out_json = run_dir / f"threshold_sweep_{args.model_name}__{suffix}.json"
    out_json.write_text(json.dumps({
        "model_name": args.model_name,
        "steps": args.steps,
        "sweep": sweep,
    }, indent=2), encoding="utf-8")

    out_csv = run_dir / f"threshold_sweep_{args.model_name}__{suffix}.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["threshold", "f1_macro", "auc", "fpr", "fnr", "n"])
        w.writeheader()
        w.writerows(sweep)

    print(f"[ok] Wrote: {out_json}")
    print(f"[ok] Wrote: {out_csv}")


if __name__ == "__main__":
    main()

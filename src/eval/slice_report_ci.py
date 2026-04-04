"""
Computes per-slice evaluation metrics with bootstrap CIs from a single run's prediction CSV.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Any, List

import numpy as np

from src.eval.slices import compute_slice_metrics, group_indices
from src.eval.bootstrap_ci import bootstrap_ci


def read_preds_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--slice_by", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--min_n", type=int, default=20)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    preds_path = run_dir / f"preds_{args.model_name}.csv"
    if not preds_path.exists():
        raise FileNotFoundError(f"Missing preds file: {preds_path}")

    rows = read_preds_csv(preds_path)
    if not rows:
        raise ValueError("No rows in preds CSV")

    if args.slice_by not in rows[0]:
        raise ValueError(f"slice_by={args.slice_by} not found in preds columns")

    y = np.array([int(r["label"]) for r in rows], dtype=int)
    p1 = np.array([float(r["p1"]) for r in rows], dtype=float)
    slice_vals = [r.get(args.slice_by, "") for r in rows]

    groups = group_indices(slice_vals)

    out = {
        "model_name": args.model_name,
        "slice_by": args.slice_by,
        "threshold": args.threshold,
        "min_n": args.min_n,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "slices": {}
    }

    flat_rows = []

    for key, idxs in groups.items():
        if len(idxs) < args.min_n:
            continue

        yy = y[idxs]
        pp = p1[idxs]
        m = compute_slice_metrics(yy, pp, threshold=args.threshold)

        # Bootstrap CIs for key metrics
        def f1_fn(a, b):
            return compute_slice_metrics(a, b, threshold=args.threshold).f1_macro

        def fpr_fn(a, b):
            return compute_slice_metrics(a, b, threshold=args.threshold).fpr

        def fnr_fn(a, b):
            return compute_slice_metrics(a, b, threshold=args.threshold).fnr

        f1_ci = bootstrap_ci(yy, pp, f1_fn, n_boot=args.n_boot, seed=args.seed)
        fpr_ci = bootstrap_ci(yy, pp, fpr_fn, n_boot=args.n_boot, seed=args.seed + 1)
        fnr_ci = bootstrap_ci(yy, pp, fnr_fn, n_boot=args.n_boot, seed=args.seed + 2)

        out["slices"][key] = {
            "n": m.n,
            "f1_macro": m.f1_macro,
            "f1_ci95": {"low": f1_ci.low, "high": f1_ci.high},
            "auc": m.auc,
            "fpr": m.fpr,
            "fpr_ci95": {"low": fpr_ci.low, "high": fpr_ci.high},
            "fnr": m.fnr,
            "fnr_ci95": {"low": fnr_ci.low, "high": fnr_ci.high},
            "confusion": m.confusion,
        }

        flat_rows.append({
            "slice": key,
            "n": m.n,
            "f1_macro": m.f1_macro,
            "f1_ci_low": f1_ci.low,
            "f1_ci_high": f1_ci.high,
            "fpr": m.fpr,
            "fpr_ci_low": fpr_ci.low,
            "fpr_ci_high": fpr_ci.high,
            "fnr": m.fnr,
            "fnr_ci_low": fnr_ci.low,
            "fnr_ci_high": fnr_ci.high,
        })

    out_json = run_dir / f"slice_{args.slice_by}_{args.model_name}_ci.json"
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")

    out_csv = run_dir / f"slice_{args.slice_by}_{args.model_name}_ci.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "slice","n",
                "f1_macro","f1_ci_low","f1_ci_high",
                "fpr","fpr_ci_low","fpr_ci_high",
                "fnr","fnr_ci_low","fnr_ci_high",
            ]
        )
        w.writeheader()
        w.writerows(sorted(flat_rows, key=lambda r: (-r["n"], r["slice"])))

    print(f"[ok] Wrote: {out_json}")
    print(f"[ok] Wrote: {out_csv}")
    print(f"[info] Reported {len(flat_rows)} slices with CIs")


if __name__ == "__main__":
    main()

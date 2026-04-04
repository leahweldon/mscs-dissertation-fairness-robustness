"""
Computes per-slice evaluation metrics from prediction CSVs for a single run.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Any, List

import numpy as np

from src.eval.slices import compute_slice_metrics, group_indices


def read_preds_csv(path: Path) -> Dict[str, Any]:
    rows = list(csv.DictReader(path.open("r", encoding="utf-8", newline="")))
    if not rows:
        raise ValueError(f"No rows in preds file: {path}")
    return {"rows": rows, "fieldnames": list(rows[0].keys())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, help="Path to a run directory under results/runs/")
    ap.add_argument("--model_name", required=True, help="Model name used in preds_<model>.csv")
    ap.add_argument("--slice_by", required=True, help="Metadata column to slice by (e.g., functionality, target_ident)")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--min_n", type=int, default=20, help="Minimum slice size to report")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    preds_path = run_dir / f"preds_{args.model_name}.csv"
    if not preds_path.exists():
        raise FileNotFoundError(f"Missing preds file: {preds_path}")

    data = read_preds_csv(preds_path)
    rows: List[Dict[str, str]] = data["rows"]

    if args.slice_by not in rows[0]:
        raise ValueError(f"slice_by={args.slice_by} not found in preds columns: {list(rows[0].keys())}")

    y = np.array([int(r["label"]) for r in rows], dtype=int)
    p1 = np.array([float(r["p1"]) for r in rows], dtype=float)
    slice_vals = [r.get(args.slice_by, "") for r in rows]

    groups = group_indices(slice_vals)

    out = {"model_name": args.model_name, "slice_by": args.slice_by, "threshold": args.threshold, "slices": {}}
    flat_rows = []

    for key, idxs in groups.items():
        if len(idxs) < args.min_n:
            continue
        m = compute_slice_metrics(y[idxs], p1[idxs], threshold=args.threshold)
        out["slices"][key] = {
            "n": m.n,
            "f1_macro": m.f1_macro,
            "auc": m.auc,
            "fpr": m.fpr,
            "fnr": m.fnr,
            "confusion": m.confusion,
        }
        flat_rows.append({
            "slice": key,
            "n": m.n,
            "f1_macro": m.f1_macro,
            "auc": m.auc if m.auc is not None else "",
            "fpr": m.fpr,
            "fnr": m.fnr,
        })

    out_json = run_dir / f"slice_{args.slice_by}_{args.model_name}.json"
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")

    out_csv = run_dir / f"slice_{args.slice_by}_{args.model_name}.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["slice", "n", "f1_macro", "auc", "fpr", "fnr"])
        w.writeheader()
        w.writerows(sorted(flat_rows, key=lambda r: (-r["n"], r["slice"])))

    print(f"[ok] Wrote: {out_json}")
    print(f"[ok] Wrote: {out_csv}")
    print(f"[info] Reported {len(flat_rows)} slices (min_n={args.min_n})")


if __name__ == "__main__":
    main()

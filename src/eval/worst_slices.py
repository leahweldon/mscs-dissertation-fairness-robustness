"""
Identifies the worst-performing slices by a given metric from slice report CSVs.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import List, Dict, Any, Tuple


def read_slice_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def top_k(rows: List[Dict[str, str]], metric: str, k: int, min_n: int) -> List[Dict[str, Any]]:
    out = []
    for r in rows:
        n = int(float(r["n"]))
        if n < min_n:
            continue
        val = float(r[metric])
        out.append({**r, metric: val, "n": n})
    out.sort(key=lambda x: x[metric], reverse=True)
    return out[:k]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--slice_by", required=True, choices=["functionality", "target_ident"])
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--min_n", type=int, default=20)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    csv_path = run_dir / f"slice_{args.slice_by}_{args.model_name}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing slice csv: {csv_path}")

    rows = read_slice_csv(csv_path)

    # Worst by FNR (missed hateful) and FPR (over-flag benign)
    worst_fnr = top_k(rows, "fnr", args.k, args.min_n)
    worst_fpr = top_k(rows, "fpr", args.k, args.min_n)

    out = {
        "model_name": args.model_name,
        "slice_by": args.slice_by,
        "k": args.k,
        "min_n": args.min_n,
        "worst_fnr": worst_fnr,
        "worst_fpr": worst_fpr,
    }

    out_json = run_dir / f"worst_{args.slice_by}_{args.model_name}.json"
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"[ok] Wrote: {out_json}")


if __name__ == "__main__":
    main()

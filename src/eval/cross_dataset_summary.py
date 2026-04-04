"""
Aggregates per-model metrics across multiple run directories into a cross-dataset summary CSV.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Any, List

import pandas as pd

_BASE = Path(__file__).resolve().parents[2]
_DEFAULT_OUT = str(_BASE / "docs" / "analysis" / "cross_dataset_summary.csv")


def load_json(p: Path) -> Dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dirs", nargs="+", required=True, help="List of run directories")
    ap.add_argument("--out_csv", default=_DEFAULT_OUT)
    args = ap.parse_args()

    rows: List[Dict[str, Any]] = []

    for rd in args.run_dirs:
        run_dir = Path(rd)
        comp = run_dir / "comparison.json"
        if not comp.exists():
            print(f"[warn] Missing comparison.json in {run_dir}, skipping")
            continue

        comp_data = load_json(comp)
        dataset = comp_data.get("dataset", {})
        dataset_type = dataset.get("type", "unknown")
        dataset_id = dataset.get("hf_id") or dataset.get("path") or dataset_type

        threshold = comp_data.get("threshold", None)

        for m in comp_data.get("models", []):
            rows.append({
                "run_dir": str(run_dir),
                "dataset_type": dataset_type,
                "dataset_id": dataset_id,
                "model": m.get("model_name"),
                "hf_id": m.get("hf_id"),
                "n": m.get("n"),
                "threshold": threshold,
                "f1_macro": m.get("f1_macro"),
                "auc": m.get("auc"),
                "fpr": m.get("fpr"),
                "fnr": m.get("fnr"),
                "num_labels": m.get("num_labels"),
            })

    df = pd.DataFrame(rows)
    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"[ok] Wrote: {out}")


if __name__ == "__main__":
    main()

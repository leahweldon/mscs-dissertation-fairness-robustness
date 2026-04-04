"""
Generates a per-model metrics summary from a single experiment run directory.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import List, Dict, Any


MODELS = ["hap38m", "roberta_toxicity", "detoxify_unbiased", "distilbert_toxic"]


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--out_prefix", default="summary_models")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    rows: List[Dict[str, Any]] = []

    for m in MODELS:
        j = run_dir / f"metrics_{m}.json"
        if not j.exists():
            continue
        data = load_json(j)
        rows.append({
            "model": m,
            "hf_id": data.get("hf_id", ""),
            "n": data.get("n", ""),
            "threshold": data.get("threshold", ""),
            "f1_macro": data.get("f1_macro", ""),
            "auc": data.get("auc", ""),
            "fpr": data.get("fpr", ""),
            "fnr": data.get("fnr", ""),
            "num_labels": data.get("num_labels", ""),
            "activation": data.get("activation", ""),
            "projection": (data.get("binary_projection", {}) or {}).get("method", ""),
        })

    # write CSV
    out_csv = run_dir / f"{args.out_prefix}.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        w.writeheader()
        w.writerows(rows)

    # write Markdown table
    out_md = run_dir / f"{args.out_prefix}.md"
    if rows:
        headers = list(rows[0].keys())
        lines = []
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("|" + "|".join(["---"] * len(headers)) + "|")
        for r in rows:
            lines.append("| " + " | ".join(str(r[h]) for h in headers) + " |")
        out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[ok] Wrote: {out_csv}")
    print(f"[ok] Wrote: {out_md}")


if __name__ == "__main__":
    main()

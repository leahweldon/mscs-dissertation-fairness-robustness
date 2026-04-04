"""
Extracts and formats per-class precision, recall, and F1 from a run metrics JSON.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--model_name", required=True)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    metrics_path = run_dir / f"metrics_{args.model_name}.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing: {metrics_path}")

    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    report = data.get("classification_report", {})
    class_names = data.get("class_names")

    # sklearn report dict keys for classes are "0","1","2", etc.
    rows = []
    for k, v in report.items():
        if k in ("accuracy", "macro avg", "weighted avg"):
            continue
        if not isinstance(v, dict):
            continue
        rows.append({
            "class": k,
            "precision": v.get("precision", ""),
            "recall": v.get("recall", ""),
            "f1": v.get("f1-score", ""),
            "support": v.get("support", ""),
        })

    out_csv = run_dir / f"per_class_report_{args.model_name}.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["class", "precision", "recall", "f1", "support"])
        w.writeheader()
        w.writerows(rows)

    out_md = run_dir / f"per_class_report_{args.model_name}.md"
    lines = []
    lines.append("| class | precision | recall | f1 | support |")
    lines.append("|---|---:|---:|---:|---:|")
    for r in rows:
        lines.append(f"| {r['class']} | {r['precision']} | {r['recall']} | {r['f1']} | {r['support']} |")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[ok] Wrote: {out_csv}")
    print(f"[ok] Wrote: {out_md}")


if __name__ == "__main__":
    main()

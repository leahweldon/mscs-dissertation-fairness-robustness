"""
Plots counterfactual score distributions across identity groups for a run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Any, List

import matplotlib.pyplot as plt


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--models", default="hap38m,roberta_toxicity,detoxify_unbiased,distilbert_toxic")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    models: List[str] = [m.strip() for m in args.models.split(",") if m.strip()]

    rows = []
    for m in models:
        j = run_dir / f"counterfactual_{m}.json"
        if not j.exists():
            continue
        data = load_json(j)
        by_exp = data.get("by_expectation", {})
        for exp, stats in by_exp.items():
            rows.append({
                "model": m,
                "expectation": exp,
                "n_pairs": stats.get("n"),
                "violation_rate": stats.get("violation_rate"),
                "mean_abs_delta": stats.get("mean_abs_delta"),
                "median_abs_delta": stats.get("median_abs_delta"),
            })

    # Write summary CSV
    out_csv = run_dir / "counterfactual_summary.csv"
    import csv
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model","expectation","n_pairs","violation_rate","mean_abs_delta","median_abs_delta"])
        w.writeheader()
        w.writerows(rows)

    # Plot violation rates (bar chart grouped by expectation)
    exps = sorted(set(r["expectation"] for r in rows))
    plt.figure(figsize=(10, 5))

    # Positions: groups by expectation
    width = 0.18
    x = list(range(len(exps)))

    for i, m in enumerate(models):
        ys = []
        for exp in exps:
            match = [r for r in rows if r["model"] == m and r["expectation"] == exp]
            val = match[0]["violation_rate"] if match and match[0]["violation_rate"] is not None else 0.0
            ys.append(val)
        xs = [xi + (i - (len(models)-1)/2) * width for xi in x]
        plt.bar(xs, ys, width=width, label=m)

    plt.xticks(x, exps, rotation=15)
    plt.ylim(0, 1)
    plt.ylabel("Violation rate")
    plt.title("Counterfactual fairness: violation rates by expectation")
    plt.legend(fontsize=8)
    plt.tight_layout()

    out_png = run_dir / "counterfactual_violation_rates.png"
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"[ok] Wrote: {out_csv}")
    print(f"[ok] Wrote: {out_png}")


if __name__ == "__main__":
    main()

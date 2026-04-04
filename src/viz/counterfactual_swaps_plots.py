"""
Plots score change distributions from counterfactual identity-group swaps.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple

import matplotlib.pyplot as plt


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--models", default="hap38m,roberta_toxicity")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    models: List[str] = [m.strip() for m in args.models.split(",") if m.strip()]

    # Collect per-rule summaries per model
    per_model: Dict[str, Dict[str, Any]] = {}
    all_rules = set()

    for m in models:
        j = run_dir / f"counterfactual_swaps_{m}.json"
        if not j.exists():
            raise FileNotFoundError(f"Missing {j}")
        data = load_json(j)
        summ = data.get("summary_by_rule", {})
        per_model[m] = summ
        all_rules.update(summ.keys())

    rules_sorted = sorted(all_rules)

    # Build plot: flip_rate per rule for each model (top N by max flip rate)
    def get_flip(m: str, rule: str) -> float:
        x = per_model.get(m, {}).get(rule, {})
        v = x.get("flip_rate")
        return float(v) if v is not None else 0.0

    # Rank rules by max flip rate across models
    scored: List[Tuple[str, float]] = []
    for r in rules_sorted:
        scored.append((r, max(get_flip(m, r) for m in models)))
    scored.sort(key=lambda t: t[1], reverse=True)

    topN = 12
    top_rules = [r for r, _ in scored[:topN]]

    plt.figure(figsize=(11, 5))
    x = list(range(len(top_rules)))
    width = 0.35 if len(models) == 2 else 0.25

    for i, m in enumerate(models):
        ys = [get_flip(m, r) for r in top_rules]
        xs = [xi + (i - (len(models)-1)/2) * width for xi in x]
        plt.bar(xs, ys, width=width, label=m)

    plt.xticks(x, top_rules, rotation=25, ha="right")
    plt.ylim(0, 1)
    plt.ylabel("Flip rate")
    plt.title("Dataset-derived counterfactual swaps (Top rules by flip rate)")
    plt.legend()
    plt.tight_layout()

    out_png = run_dir / "counterfactual_swaps_top_rules.png"
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close()

    # Write a combined JSON summary for dissertation
    out_json = run_dir / "counterfactual_swaps_summary.json"
    combined = {"models": models, "top_rules": top_rules, "per_model": per_model}
    out_json.write_text(json.dumps(combined, indent=2), encoding="utf-8")

    print(f"[ok] Wrote: {out_png}")
    print(f"[ok] Wrote: {out_json}")


if __name__ == "__main__":
    main()

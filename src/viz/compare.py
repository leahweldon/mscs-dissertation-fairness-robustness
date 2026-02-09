"""
Model comparison utilities.

Given per-model metrics, we:
- write a comparison.json
- generate a simple bar chart for quick report-ready comparison

We keep plotting minimal and readable by default.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt


def write_comparison_json(run_dir: Path, payload: Dict[str, Any]) -> Path:
    out = run_dir / "comparison.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def plot_model_comparison(run_dir: Path, model_metrics: List[Dict[str, Any]]) -> Path:
    """
    Create a simple comparison plot across models.

    Expected each entry in model_metrics includes:
    - model_name
    - f1_macro
    - auc
    - fpr
    - fnr
    """
    names = [m["model_name"] for m in model_metrics]

    # Keep it simple: four small bar charts in one figure
    # (We avoid fancy styling; default matplotlib is fine and consistent)
    fig = plt.figure(figsize=(10, 6))

    metrics = [
        ("F1 (macro)", [m.get("f1_macro", 0.0) for m in model_metrics]),
        ("AUC", [m.get("auc", 0.0) or 0.0 for m in model_metrics]),
        ("FPR", [m.get("fpr", 0.0) for m in model_metrics]),
        ("FNR", [m.get("fnr", 0.0) for m in model_metrics]),
    ]

    # 2x2 layout
    for idx, (title, values) in enumerate(metrics, start=1):
        ax = fig.add_subplot(2, 2, idx)
        ax.bar(names, values)
        ax.set_title(title)
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", rotation=15)

    fig.tight_layout()
    out_path = run_dir / "model_comparison.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path

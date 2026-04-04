"""
Confusion matrix heatmap for a single model run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--class_names", default="", help="Comma-separated class names (optional)")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    metrics_path = run_dir / f"metrics_{args.model_name}.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing: {metrics_path}")

    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    cm = data.get("confusion", {}).get("matrix", None)
    if cm is None:
        raise ValueError("No confusion.matrix found in metrics JSON.")

    cm = np.array(cm, dtype=float)
    n = cm.sum()
    cm_norm = cm / n if n > 0 else cm

    if args.class_names.strip():
        class_names: List[str] = [c.strip() for c in args.class_names.split(",")]
    else:
        class_names = data.get("class_names") or [str(i) for i in range(cm.shape[0])]

    plt.figure(figsize=(6, 5))
    plt.imshow(cm_norm, interpolation="nearest")
    plt.title(f"Confusion matrix (normalized): {args.model_name}")
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=30, ha="right")
    plt.yticks(tick_marks, class_names)

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()

    out = run_dir / f"confusion_{args.model_name}.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[ok] Wrote: {out}")


if __name__ == "__main__":
    main()

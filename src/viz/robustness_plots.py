from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt


def plot_paraphrase_robustness(run_dir: Path, summaries: List[Dict[str, Any]]) -> Path:
    names = [s["model_name"] for s in summaries]
    mean_abs = [s["summary"]["mean_abs_delta"] for s in summaries]
    flip = [s["summary"]["flip_rate"] for s in summaries]

    fig = plt.figure(figsize=(10, 4))
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)

    ax1.bar(names, mean_abs)
    ax1.set_title("Paraphrase robustness: mean |Δp(toxic)|")
    ax1.set_ylim(0, 1)
    ax1.tick_params(axis="x", rotation=15)

    ax2.bar(names, flip)
    ax2.set_title("Paraphrase robustness: flip rate")
    ax2.set_ylim(0, 1)
    ax2.tick_params(axis="x", rotation=15)

    fig.tight_layout()
    out = run_dir / "robustness_paraphrase_comparison.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out

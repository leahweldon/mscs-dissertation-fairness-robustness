"""
Scatter plot of human paraphrase quality ratings against automatic robustness flip rates.
"""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def _scatter(df: pd.DataFrame, x: str, y: str, out_png: Path, title: str) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)

    markers = {"llm_api": "o", "hf_t5": "s", "rules": "^", "textattack": "x"}
    fig, ax = plt.subplots()

    for backend, g in df.groupby("backend"):
        ax.scatter(g[x], g[y], label=backend, marker=markers.get(str(backend), "o"))

        for _, r in g.iterrows():
            label = f'{r["dataset"]}-{r["model"]}'
            ax.annotate(label, (r[x], r[y]), fontsize=7, xytext=(3, 3), textcoords="offset points")

    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)
    out_dir = Path(args.out_dir)

    _scatter(
        df,
        x="flip_rate",
        y="ok_rate",
        out_png=out_dir / "paraphrase_human_vs_robustness_ok_vs_flip.png",
        title="Human ok_rate vs robustness flip_rate",
    )

    _scatter(
        df,
        x="mean_abs_delta",
        y="ok_rate",
        out_png=out_dir / "paraphrase_human_vs_robustness_ok_vs_meanabs.png",
        title="Human ok_rate vs robustness mean_abs_delta",
    )

if __name__ == "__main__":
    main()

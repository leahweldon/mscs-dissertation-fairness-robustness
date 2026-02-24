import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)

    needed = {"dataset", "backend", "model", "flip_rate", "mean_abs_delta", "meaning_mean", "fluency_mean"}
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}. Found: {list(df.columns)}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def scatter(xcol: str, ycol: str, title: str, fname: str) -> None:
        plt.figure()
        for (dataset, backend), sub in df.groupby(["dataset", "backend"]):
            plt.scatter(sub[xcol], sub[ycol], label=f"{dataset}:{backend}")
        plt.xlabel(xcol)
        plt.ylabel(ycol)
        plt.title(title)
        plt.legend(fontsize="small", loc="best")
        out_path = out_dir / fname
        plt.savefig(out_path, bbox_inches="tight", dpi=200)
        plt.close()
        print(f"[ok] wrote {out_path}")

    scatter("fluency_mean", "flip_rate", "Flip rate vs fluency (human)", "flip_rate_vs_fluency.png")
    scatter("meaning_mean", "flip_rate", "Flip rate vs meaning (human)", "flip_rate_vs_meaning.png")
    scatter("fluency_mean", "mean_abs_delta", "Mean abs delta vs fluency (human)", "meanabsdelta_vs_fluency.png")
    scatter("meaning_mean", "mean_abs_delta", "Mean abs delta vs meaning (human)", "meanabsdelta_vs_meaning.png")

if __name__ == "__main__":
    main()

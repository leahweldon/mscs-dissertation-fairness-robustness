"""
Plots human paraphrase quality scores across datasets and backends.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--out_ok_png", required=True)
    ap.add_argument("--out_scores_png", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)

    order_backend = ["llm_api", "hf_t5", "rules", "textattack", "unknown"]
    df["backend"] = pd.Categorical(df["backend"], categories=order_backend, ordered=True)
    df = df.sort_values(["dataset", "backend"])

    pivot_ok = df.pivot_table(index="backend", columns="dataset", values="ok_rate", aggfunc="mean")
    ax = pivot_ok.plot(kind="bar")
    ax.set_ylabel("ok_rate")
    ax.set_title("Human paraphrase OK rate by backend and dataset")
    plt.tight_layout()
    Path(args.out_ok_png).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out_ok_png, dpi=200)
    plt.close()

    score_cols = ["meaning_mean", "fluency_mean", "identity_mean", "toxicity_mean"]
    df2 = df.copy()
    df2["backend_str"] = df2["backend"].astype(str)
    pivot_scores = df2.pivot_table(index=["backend_str"], columns="dataset", values=score_cols, aggfunc="mean")

    fig, ax = plt.subplots(figsize=(10, 5))
    pivot_scores.xs("civilcomments", axis=1, level=1).plot(kind="bar", ax=ax)
    ax.set_title("Human paraphrase mean scores (CivilComments)")
    ax.set_ylabel("mean score (0–2)")
    plt.tight_layout()
    out_scores_civil = str(args.out_scores_png).replace(".png", "_civilcomments.png")
    plt.savefig(out_scores_civil, dpi=200)
    plt.close()

    fig, ax = plt.subplots(figsize=(10, 5))
    pivot_scores.xs("hatecheck", axis=1, level=1).plot(kind="bar", ax=ax)
    ax.set_title("Human paraphrase mean scores (HateCheck)")
    ax.set_ylabel("mean score (0–2)")
    plt.tight_layout()
    out_scores_hc = str(args.out_scores_png).replace(".png", "_hatecheck.png")
    plt.savefig(out_scores_hc, dpi=200)
    plt.close()


if __name__ == "__main__":
    main()

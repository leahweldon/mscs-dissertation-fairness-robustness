"""
Bar chart of human paraphrase quality metrics for a single annotation run.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--out_png", required=True)
    ap.add_argument("--metric", default="ok_rate", choices=["ok_rate", "meaning_mean", "fluency_mean", "identity_mean", "toxicity_mean"])
    args = ap.parse_args()

    in_csv = Path(args.in_csv)
    out_png = Path(args.out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(in_csv)
    required = {"backend", "model", "n", args.metric}
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns in summary CSV: {missing}")

    df = df.copy()
    df["label"] = df["backend"].astype(str) + " / " + df["model"].astype(str)
    df = df.sort_values(["backend", "model"])

    x = df["label"].tolist()
    y = pd.to_numeric(df[args.metric], errors="coerce").fillna(0.0).tolist()

    plt.figure(figsize=(max(10, int(len(x) * 0.6)), 5))
    plt.bar(range(len(x)), y)
    plt.xticks(range(len(x)), x, rotation=45, ha="right")

    plt.ylabel(args.metric)
    plt.title(f"Paraphrase human quality: {args.metric}")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()

    print(f"[ok] Wrote: {out_png}")


if __name__ == "__main__":
    main()

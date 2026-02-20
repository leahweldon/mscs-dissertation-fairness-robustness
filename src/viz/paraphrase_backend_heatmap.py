from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--metric", required=True, choices=["flip_rate", "mean_abs_delta"])
    ap.add_argument("--out_png", required=True)
    ap.add_argument("--title", default="")
    ap.add_argument("--max_slices", type=int, default=40)
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)
    if df.empty:
        raise SystemExit(f"empty input: {args.in_csv}")

    required = {"slice_value", "backend", args.metric}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"missing columns {sorted(missing)} in {args.in_csv}")

    df = df.copy()

    if "n_pairs" in df.columns:
        df = df.sort_values(["n_pairs", "slice_value"], ascending=[False, True])
        if args.max_slices and len(df["slice_value"].unique()) > args.max_slices:
            keep = df["slice_value"].unique()[: args.max_slices]
            df = df[df["slice_value"].isin(keep)]

    pivot = df.pivot_table(index="slice_value", columns="backend", values=args.metric, aggfunc="mean")

    plt.figure(figsize=(1.2 * max(4, pivot.shape[1]) + 3, 0.45 * max(6, pivot.shape[0]) + 3))
    plt.imshow(pivot.values, aspect="auto")
    plt.colorbar(label=args.metric)
    plt.xticks(range(pivot.shape[1]), pivot.columns.tolist(), rotation=30, ha="right")
    plt.yticks(range(pivot.shape[0]), pivot.index.tolist())
    plt.title(args.title or f"{Path(args.in_csv).name} ({args.metric})")
    plt.tight_layout()
    Path(args.out_png).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out_png, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[ok] wrote {args.out_png}")


if __name__ == "__main__":
    main()

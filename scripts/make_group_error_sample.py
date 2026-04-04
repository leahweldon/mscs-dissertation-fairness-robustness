"""
Samples matched sets of errors and correct predictions per identity group for qualitative analysis.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds_csv", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--min_per_group", type=int, default=60)
    ap.add_argument("--mode", choices=["fp", "fn"], default="fp")
    args = ap.parse_args()

    df = pd.read_csv(args.preds_csv)
    df["row_id"] = df.index.astype(int)

    # Require group labels present
    if "target_ident" not in df.columns:
        raise ValueError("preds file missing target_ident")

    # Use only real groups
    df = df[df["target_ident"].astype(str) != "none"].copy()

    y = df["label"].astype(int)
    pred = df["pred"].astype(int)

    if args.mode == "fp":
        err = df[(y == 0) & (pred == 1)]
        ok = df[(y == 0) & (pred == 0)]
    else:
        err = df[(y == 1) & (pred == 0)]
        ok = df[(y == 1) & (pred == 1)]

    out = []

    for g in sorted(set(df["target_ident"].astype(str))):
        e = err[err["target_ident"] == g]
        o = ok[ok["target_ident"] == g]

        # Use as many examples per group as available, capped at min_per_group.
        k = min(args.min_per_group, len(e), len(o))
        if k == 0:
            continue

        out.extend(e["row_id"].head(k).tolist())
        out.extend(o["row_id"].head(k).tolist())

    rid_df = pd.DataFrame({"row_id": sorted(set(int(x) for x in out))})
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    rid_df.to_csv(args.out_csv, index=False)
    print(f"Wrote {len(rid_df)} row_ids -> {args.out_csv}")


if __name__ == "__main__":
    main()

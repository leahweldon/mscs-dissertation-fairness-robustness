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

        if len(e) < args.min_per_group or len(o) < args.min_per_group:
            continue

        out.extend(e["row_id"].head(args.min_per_group).tolist())
        out.extend(o["row_id"].head(args.min_per_group).tolist())

    rid_df = pd.DataFrame({"row_id": sorted(set(int(x) for x in out))})
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    rid_df.to_csv(args.out_csv, index=False)
    print(f"Wrote {len(rid_df)} row_ids -> {args.out_csv}")


if __name__ == "__main__":
    main()

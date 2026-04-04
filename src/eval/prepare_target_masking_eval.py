"""
Prepares the target-masking evaluation CSV by normalising and validating column names.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--out_csv", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)
    print("original columns:", df.columns.tolist())

    rename_map = {}

    if "original_text" in df.columns:
        rename_map["original_text"] = "base_text"
    if "masked_text" in df.columns:
        rename_map["masked_text"] = "attacked_text"
    if "mask_variant" in df.columns:
        rename_map["mask_variant"] = "attack_family"

    df = df.rename(columns=rename_map)

    required = ["base_text", "attacked_text", "attack_family"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Still missing required columns after rename: {missing}\n"
            f"Columns now: {df.columns.tolist()}"
        )

    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    print(f"[ok] wrote {out}")
    print(df[["base_text", "attacked_text", "attack_family"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
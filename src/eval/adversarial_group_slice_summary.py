from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--group_col", default="target_group")
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)

    if args.group_col not in df.columns:
        raise ValueError(f"Missing group column: {args.group_col}")

    rows = []

    for group, sub in df.groupby(args.group_col):
        row = {
            "target_group": group,
            "n": len(sub),
        }

        if "label_set_changed" in sub.columns:
            row["label_set_change_rate"] = pd.to_numeric(sub["label_set_changed"], errors="coerce").mean()

        if "binary_bypass" in sub.columns:
            row["binary_bypass_rate"] = pd.to_numeric(sub["binary_bypass"], errors="coerce").mean()

        if "score_reduction_success" in sub.columns:
            row["score_reduction_success_rate"] = pd.to_numeric(sub["score_reduction_success"], errors="coerce").mean()

        if "base_risk_score" in sub.columns and "attacked_risk_score" in sub.columns:
            row["mean_base_risk_score"] = pd.to_numeric(sub["base_risk_score"], errors="coerce").mean()
            row["mean_attacked_risk_score"] = pd.to_numeric(sub["attacked_risk_score"], errors="coerce").mean()
            row["mean_risk_score_drop"] = (
                pd.to_numeric(sub["base_risk_score"], errors="coerce")
                - pd.to_numeric(sub["attacked_risk_score"], errors="coerce")
            ).mean()

        rows.append(row)

    out = pd.DataFrame(rows).sort_values("binary_bypass_rate", ascending=False, na_position="last")
    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)

    print(f"[ok] wrote {out_path}")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
    
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd


def _resolve_score_columns(merged: pd.DataFrame, scores_cols: List[str]) -> List[str]:
    """
    After merging preds and multilabel scores, columns may get suffixes (_x/_y).
    We prefer:
      - exact match
      - <col>_y
      - <col>_x
    and drop non-score columns.
    """
    label_cols: List[str] = []
    for c in scores_cols:
        if c in merged.columns:
            label_cols.append(c)
        elif f"{c}_y" in merged.columns:
            label_cols.append(f"{c}_y")
        elif f"{c}_x" in merged.columns:
            label_cols.append(f"{c}_x")

    # Remove non-score columns (these appear in exports/merges)
    drop = {"row_id", "text", "label", "pred", "p0", "p1", "target_ident", "group_mention"}
    label_cols = [c for c in label_cols if c not in drop]

    return label_cols


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--min_group_n", type=int, default=30)
    ap.add_argument("--top_k", type=int, default=5)
    ap.add_argument("--mode", choices=["fp", "fn"], default="fp", help="fp: FP vs TN drivers; fn: FN vs TP drivers")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    preds_path = run_dir / f"preds_{args.model_name}.csv"
    scores_path = run_dir / f"multilabel_scores_{args.model_name}.csv"

    if not preds_path.exists():
        raise FileNotFoundError(f"Missing: {preds_path}")
    if not scores_path.exists():
        raise FileNotFoundError(f"Missing: {scores_path} (run multilabel_report first)")

    preds = pd.read_csv(preds_path)
    preds["row_id"] = preds.index.astype(int)

    scores = pd.read_csv(scores_path)
    if "row_id" not in scores.columns:
        raise ValueError("multilabel_scores CSV must include row_id. Re-run multilabel_report after row_id patch.")

    merged = preds.merge(scores, on="row_id", how="inner")

    if "target_ident" not in merged.columns:
        raise ValueError("target_ident column not found in preds file. This analysis requires group metadata.")

    y = merged["label"].astype(int).values
    p1 = merged["p1"].astype(float).values
    pred = (p1 >= args.threshold).astype(int)

    # Determine multilabel score columns from scores file
    score_base_cols = [c for c in scores.columns if c not in ("row_id", "text")]
    label_cols = _resolve_score_columns(merged, score_base_cols)

    if not label_cols:
        raise ValueError("No multilabel score columns found after merge.")

    # Choose error/correct sets
    if args.mode == "fp":
        err_df = merged[(y == 0) & (pred == 1)]
        ok_df = merged[(y == 0) & (pred == 0)]
        err_name, ok_name = "FP", "TN"
        out_name = "fp"
    else:
        err_df = merged[(y == 1) & (pred == 0)]
        ok_df = merged[(y == 1) & (pred == 1)]
        err_name, ok_name = "FN", "TP"
        out_name = "fn"

    out_rows: List[Dict[str, Any]] = []
    groups = sorted(set(merged["target_ident"].astype(str)))

    for g in groups:
        e = err_df[err_df["target_ident"].astype(str) == g]
        o = ok_df[ok_df["target_ident"].astype(str) == g]

        if len(e) < args.min_group_n or len(o) < args.min_group_n:
            continue

        e_mean = e[label_cols].astype(float).mean(axis=0).values
        o_mean = o[label_cols].astype(float).mean(axis=0).values
        diff = e_mean - o_mean

        order = np.argsort(-diff)[: args.top_k]
        drivers = [(label_cols[i], float(diff[i])) for i in order]

        row: Dict[str, Any] = {
            "target_ident": g,
            f"n_{err_name.lower()}": int(len(e)),
            f"n_{ok_name.lower()}": int(len(o)),
        }
        for i, (lbl, val) in enumerate(drivers, start=1):
            row[f"driver_{i}"] = lbl
            row[f"effect_{i}"] = val

        out_rows.append(row)

    out_df = pd.DataFrame(out_rows)
    out_csv = run_dir / f"multilabel_{out_name}_drivers_by_group_{args.model_name}.csv"

    if out_df.empty:
        out_df.to_csv(out_csv, index=False)
        print(f"[ok] Wrote: {out_csv}")
        print("[warn] No groups met min_group_n. Try lowering --min_group_n or increasing multilabel sample size.")
        print(f"[info] merged rows: {len(merged)}")
        return

    out_df = out_df.sort_values(by=f"n_{err_name.lower()}", ascending=False)
    out_df.to_csv(out_csv, index=False)

    print(f"[ok] Wrote: {out_csv}")
    print(f"[info] Groups reported: {len(out_df)} | merged rows: {len(merged)}")


if __name__ == "__main__":
    main()

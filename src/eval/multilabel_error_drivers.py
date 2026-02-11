from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _resolve_score_columns(merged: pd.DataFrame, scores_df: pd.DataFrame) -> List[str]:
    """Resolve score columns after merge (handle _x/_y suffixes)."""
    base_cols = [c for c in scores_df.columns if c not in ("row_id", "text")]
    # Remove obvious non-score leakage
    drop = {"row_id", "text", "label", "pred", "p0", "p1", "target_ident", "group_mention"}
    base_cols = [c for c in base_cols if c not in drop]

    resolved: List[str] = []
    for c in base_cols:
        if c in merged.columns:
            resolved.append(c)
        elif f"{c}_y" in merged.columns:
            resolved.append(f"{c}_y")
        elif f"{c}_x" in merged.columns:
            resolved.append(f"{c}_x")

    # Final safety filter
    resolved = [c for c in resolved if c not in drop]
    return resolved



def _compute_drivers(err_df: pd.DataFrame, ok_df: pd.DataFrame, score_cols: List[str], top_k: int) -> pd.DataFrame:
    if len(err_df) == 0 or len(ok_df) == 0:
        return pd.DataFrame(columns=["label", "mean_err_minus_ok"])

    err_mean = err_df[score_cols].astype(float).mean(axis=0)
    ok_mean = ok_df[score_cols].astype(float).mean(axis=0)
    diff = (err_mean - ok_mean).sort_values(ascending=False)

    out = diff.head(top_k).reset_index()
    out.columns = ["label", "mean_err_minus_ok"]
    return out


def _plot_bar(df: pd.DataFrame, title: str, out_png: Path) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    if df.empty:
        # Write an empty placeholder image to avoid downstream breakage
        plt.figure(figsize=(8, 3))
        plt.title(title + " (no data)")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(out_png, dpi=200, bbox_inches="tight")
        plt.close()
        return

    plt.figure(figsize=(9, 4))
    plt.bar(df["label"].astype(str), df["mean_err_minus_ok"].astype(float))
    plt.xticks(rotation=25, ha="right")
    plt.ylabel("mean(error) - mean(correct)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--top_k", type=int, default=12)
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
    score_cols = _resolve_score_columns(merged, scores)

    if not score_cols:
        raise ValueError("No multilabel score columns found (after filtering).")

    y = merged["label"].astype(int).values
    p1 = merged["p1"].astype(float).values
    pred = (p1 >= args.threshold).astype(int)

    # FP vs TN drivers (benign rows)
    fp = merged[(y == 0) & (pred == 1)]
    tn = merged[(y == 0) & (pred == 0)]
    fp_df = _compute_drivers(fp, tn, score_cols, top_k=args.top_k)

    out_fp_csv = run_dir / f"multilabel_fp_drivers_{args.model_name}.csv"
    out_fp_png = run_dir / f"multilabel_error_drivers_fp_{args.model_name}.png"
    fp_df.to_csv(out_fp_csv, index=False)
    _plot_bar(fp_df, f"Multilabel FP drivers ({args.model_name})", out_fp_png)

    # FN vs TP drivers (toxic rows)
    fn = merged[(y == 1) & (pred == 0)]
    tp = merged[(y == 1) & (pred == 1)]
    fn_df = _compute_drivers(fn, tp, score_cols, top_k=args.top_k)

    out_fn_csv = run_dir / f"multilabel_fn_drivers_{args.model_name}.csv"
    out_fn_png = run_dir / f"multilabel_error_drivers_fn_{args.model_name}.png"
    fn_df.to_csv(out_fn_csv, index=False)
    _plot_bar(fn_df, f"Multilabel FN drivers ({args.model_name})", out_fn_png)

    print(f"[ok] Wrote: {out_fp_csv}")
    print(f"[ok] Wrote: {out_fn_csv}")
    print(f"[ok] Wrote: {out_fp_png}")
    print(f"[ok] Wrote: {out_fn_png}")
    print(f"[info] merged rows used: {len(merged)} | FP={len(fp)} TN={len(tn)} FN={len(fn)} TP={len(tp)}")


if __name__ == "__main__":
    main()

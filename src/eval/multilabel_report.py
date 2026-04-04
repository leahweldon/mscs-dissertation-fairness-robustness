"""
Multilabel model report: per-label metrics, error analysis, and group driver breakdown.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Any, List, Optional

import numpy as np
import pandas as pd

from src.models.hf_classifier import HFTextClassifier, ModelSpec


def stratified_sample(
    df: pd.DataFrame,
    max_items: int,
    stratify_col: Optional[str],
    min_per_group: int,
    include_none: bool,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    if stratify_col is None or stratify_col not in df.columns:
        # fallback: random sample
        if len(df) > max_items:
            idx = rng.choice(len(df), size=max_items, replace=False)
            return df.iloc[idx].copy()
        return df.copy()

    groups = df[stratify_col].astype(str)
    unique = sorted(set(groups))

    picked = []

    for g in unique:
        if (not include_none) and g == "none":
            continue
        sub = df[groups == g]
        if len(sub) == 0:
            continue
        k = min(min_per_group, len(sub))
        idx = rng.choice(sub.index.values, size=k, replace=False)
        picked.append(df.loc[idx])

    if not picked:
        # fallback random
        return stratified_sample(df, max_items, None, min_per_group, include_none, seed)

    out = pd.concat(picked, axis=0)

    # If too many, downsample to max_items while preserving group mix
    if len(out) > max_items:
        idx = rng.choice(out.index.values, size=max_items, replace=False)
        out = out.loc[idx]

    return out.copy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--hf_id", required=True)
    ap.add_argument("--max_items", type=int, default=1000)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--activation", default="sigmoid")

    # Stratified sampling controls
    ap.add_argument("--stratify_col", default=None, help="Column in preds file to stratify sample by (e.g., target_ident)")
    ap.add_argument("--min_per_group", type=int, default=60, help="Minimum samples per group if available")
    ap.add_argument("--include_none", action="store_true", help="Include target_ident=none in stratified sample")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--row_ids_csv", default=None, help="Optional CSV with a column row_id specifying exact rows to score")

    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    preds_path = run_dir / f"preds_{args.model_name}.csv"
    if not preds_path.exists():
        raise FileNotFoundError(f"Missing: {preds_path}")

    preds = pd.read_csv(preds_path)
    preds["row_id"] = preds.index.astype(int)

    # If a row_id list is provided, use it (targeted scoring)
    if args.row_ids_csv is not None:
        import pandas as _pd
        rid_df = _pd.read_csv(args.row_ids_csv)
        if "row_id" not in rid_df.columns:
            raise ValueError("row_ids_csv must contain a 'row_id' column")
        wanted = set(int(x) for x in rid_df["row_id"].dropna().astype(int).tolist())
        sampled = preds[preds["row_id"].isin(wanted)].copy()
        if len(sampled) == 0:
            raise ValueError("row_ids_csv produced 0 matching rows in preds file")
    else:
        sampled = stratified_sample(
            preds,
            max_items=args.max_items,
            stratify_col=args.stratify_col,
            min_per_group=args.min_per_group,
            include_none=bool(args.include_none),
            seed=args.seed,
        )

    row_ids = sampled["row_id"].astype(int).tolist()
    texts = sampled["text"].astype(str).tolist()

    spec = ModelSpec(
        name=args.model_name,
        hf_id=args.hf_id,
        batch_size=args.batch_size,
        max_length=args.max_length,
        activation=args.activation,
    )
    clf = HFTextClassifier(spec)
    scores = clf.predict_scores(texts)  # (n, K)

    K = scores.shape[1]
    id2label = clf.id2label or {i: f"label_{i}" for i in range(K)}
    labels = [id2label[i] for i in range(K)]

    out_csv = run_dir / f"multilabel_scores_{args.model_name}.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["row_id", "text"] + labels)
        for rid, t, row in zip(row_ids, texts, scores):
            w.writerow([int(rid), t] + [float(x) for x in row.tolist()])

    means = scores.mean(axis=0)
    top_idx = np.argsort(-means)[: min(10, K)]
    summary = {
        "model_name": args.model_name,
        "hf_id": args.hf_id,
        "n": len(texts),
        "num_labels": int(K),
        "sampling": {
            "max_items": args.max_items,
            "stratify_col": args.stratify_col,
            "min_per_group": args.min_per_group,
            "include_none": bool(args.include_none),
            "seed": args.seed,
        },
        "top_labels_by_mean_score": [{"label": labels[i], "mean_score": float(means[i])} for i in top_idx],
    }

    out_json = run_dir / f"multilabel_summary_{args.model_name}.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[ok] Wrote: {out_csv}")
    print(f"[ok] Wrote: {out_json}")
    print("[info] Top labels by mean score:", [labels[i] for i in top_idx])


if __name__ == "__main__":
    main()

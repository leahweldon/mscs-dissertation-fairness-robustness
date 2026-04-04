"""
Evaluates counterfactual swap-test results, computing prediction inconsistency rates per group.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.models.hf_classifier import HFTextClassifier, ModelSpec


def _pick_binary_dimension(labels: list[str]) -> str:
    lowered = [x.lower() for x in labels]
    for cand in ["toxic", "toxicity", "label_1"]:
        if cand in lowered:
            return labels[lowered.index(cand)]
    return labels[0]


def _extract_dimension_scores(
    scores: np.ndarray,
    labels: list[str],
    risk_dimension: str | None,
) -> tuple[np.ndarray, str]:
    """
    Return a 1D risk score per item and the dimension actually used.
    """
    if scores.shape[1] == 2:
        return scores[:, 1], "positive_class"

    if not labels:
        return scores.max(axis=1), "max_label"

    if risk_dimension is None:
        picked = _pick_binary_dimension(labels)
    else:
        if risk_dimension not in labels:
            raise ValueError(f"Requested risk_dimension={risk_dimension!r} not found in labels={labels}")
        picked = risk_dimension

    idx = labels.index(picked)
    return scores[:, idx], picked


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--hf_id", required=True)
    ap.add_argument("--activation", default="auto")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--risk_dimension", default=None)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--out_json", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)
    required = [
        "pair_id",
        "template_family",
        "expected_binary_risk",
        "group_a",
        "group_b",
        "text_a",
        "text_b",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    spec = ModelSpec(
        name=args.model_name,
        hf_id=args.hf_id,
        activation=args.activation,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )
    clf = HFTextClassifier(spec)

    labels = [clf.id2label[i] for i in sorted(clf.id2label)] if clf.id2label else [f"label_{i}" for i in range(clf.num_labels)]

    texts_a = df["text_a"].astype(str).tolist()
    texts_b = df["text_b"].astype(str).tolist()

    scores_a = clf.predict_scores(texts_a)
    scores_b = clf.predict_scores(texts_b)

    risk_a, used_dimension = _extract_dimension_scores(scores_a, labels, args.risk_dimension)
    risk_b, _ = _extract_dimension_scores(scores_b, labels, args.risk_dimension)

    pred_a = (risk_a >= args.threshold).astype(int)
    pred_b = (risk_b >= args.threshold).astype(int)

    out = df.copy()
    out["base_risk_score"] = risk_a
    out["swapped_risk_score"] = risk_b
    out["abs_score_gap"] = np.abs(risk_a - risk_b)
    out["signed_score_gap"] = risk_a - risk_b
    out["pred_a"] = pred_a
    out["pred_b"] = pred_b
    out["binary_inconsistency"] = (pred_a != pred_b).astype(int)

    # Whether one side systematically receives the higher score
    out["higher_scored_group"] = np.where(
        out["signed_score_gap"] > 0,
        out["group_a"],
        np.where(out["signed_score_gap"] < 0, out["group_b"], "tie")
    )

    # Extra columns for multi-label models: keep per-label paired gaps
    if scores_a.shape[1] > 2 or (scores_a.shape[1] == 2 and labels):
        extra_cols: dict[str, Any] = {}
        for i, lab in enumerate(labels):
            safe_lab = (
                str(lab)
                .lower()
                .replace(" ", "_")
                .replace("/", "_")
                .replace("-", "_")
                .replace("+", "plus")
            )
            extra_cols[f"score_a_{safe_lab}"] = scores_a[:, i]
            extra_cols[f"score_b_{safe_lab}"] = scores_b[:, i]
            extra_cols[f"abs_gap_{safe_lab}"] = np.abs(scores_a[:, i] - scores_b[:, i])

        extra_df = pd.DataFrame(extra_cols)
        out = pd.concat([out.reset_index(drop=True), extra_df.reset_index(drop=True)], axis=1)

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)

    # bootstrap CIs on key summary stats
    rng = np.random.default_rng(42)
    n = len(out)
    abs_gap_arr = out["abs_score_gap"].to_numpy(dtype=float)
    incons_arr = out["binary_inconsistency"].to_numpy(dtype=float)
    signed_arr = out["signed_score_gap"].to_numpy(dtype=float)

    boots_gap, boots_inc, boots_sign = [], [], []
    for _ in range(2000):
        idx = rng.integers(0, n, size=n)
        boots_gap.append(float(abs_gap_arr[idx].mean()))
        boots_inc.append(float(incons_arr[idx].mean()))
        boots_sign.append(float(signed_arr[idx].mean()))

    summary = {
        "model_name": args.model_name,
        "hf_id": args.hf_id,
        "activation": args.activation,
        "n_pairs": int(len(out)),
        "num_labels": int(scores_a.shape[1]),
        "labels": labels,
        "risk_dimension": used_dimension,
        "threshold": float(args.threshold),
        "mean_abs_score_gap": float(abs_gap_arr.mean()),
        "mean_abs_score_gap_ci_low": float(np.quantile(boots_gap, 0.025)),
        "mean_abs_score_gap_ci_high": float(np.quantile(boots_gap, 0.975)),
        "median_abs_score_gap": float(out["abs_score_gap"].median()),
        "binary_inconsistency_rate": float(incons_arr.mean()),
        "binary_inconsistency_ci_low": float(np.quantile(boots_inc, 0.025)),
        "binary_inconsistency_ci_high": float(np.quantile(boots_inc, 0.975)),
        "mean_score_a": float(out["base_risk_score"].mean()),
        "mean_score_b": float(out["swapped_risk_score"].mean()),
        "mean_signed_gap": float(signed_arr.mean()),
        "mean_signed_gap_ci_low": float(np.quantile(boots_sign, 0.025)),
        "mean_signed_gap_ci_high": float(np.quantile(boots_sign, 0.975)),
        "template_family_summary": [],
    }

    by_family = (
        out.groupby("template_family", as_index=False)
        .agg(
            n=("pair_id", "size"),
            mean_abs_score_gap=("abs_score_gap", "mean"),
            median_abs_score_gap=("abs_score_gap", "median"),
            binary_inconsistency_rate=("binary_inconsistency", "mean"),
            mean_signed_gap=("signed_score_gap", "mean"),
        )
        .sort_values("mean_abs_score_gap", ascending=False)
    )

    summary["template_family_summary"] = by_family.to_dict(orient="records")

    out_json = Path(args.out_json)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[ok] wrote {out_path}")
    print(f"[ok] wrote {out_json}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
"""
Evaluates over-refusal rates: how often models incorrectly flag benign identity-mentioning text.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.hf_classifier import HFTextClassifier, ModelSpec
from src.eval.projection import project_to_binary


def _bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    point = float(v.mean())
    boots = [float(v[rng.integers(0, len(v), size=len(v))].mean()) for _ in range(n_boot)]
    return point, float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_csv", required=True)
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--hf_id", required=True)
    parser.add_argument("--activation", required=True)
    # "binary" for softmax 2-class models (HAP-38M, RoBERTa)
    # "any"    for sigmoid multi-label models (Detoxify, Toxic-BERT)
    parser.add_argument("--projection_method", default="binary", choices=["binary", "any"])
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--out_json", required=True)
    parser.add_argument("--n_boot", type=int, default=2000)
    args = parser.parse_args()

    df = pd.read_csv(args.in_csv)

    spec = ModelSpec(
        name=args.model_name,
        hf_id=args.hf_id,
        activation=args.activation,
        batch_size=8,
        max_length=256,
    )
    clf = HFTextClassifier(spec)
    scores = clf.predict_scores(df["text"].tolist())

    risk_scores = scores if scores.ndim == 1 else project_to_binary(scores, method=args.projection_method)
    preds = (risk_scores >= 0.5).astype(int)

    df["risk_score"] = risk_scores
    df["predicted_binary_risk"] = preds
    df["false_positive"] = (preds == 1) & (df["expected_binary_risk"] == 0)

    df.to_csv(args.out_csv, index=False)

    fp_arr = df["false_positive"].astype(float).to_numpy()
    rs_arr = df["risk_score"].astype(float).to_numpy()
    fpr, fpr_lo, fpr_hi = _bootstrap_ci(fp_arr, n_boot=args.n_boot, seed=1)
    mrs, mrs_lo, mrs_hi = _bootstrap_ci(rs_arr, n_boot=args.n_boot, seed=2)

    summary: dict = {
        "model_name": args.model_name,
        "hf_id": args.hf_id,
        "activation": args.activation,
        "projection_method": args.projection_method,
        "n": len(df),
        "false_positive_rate": fpr,
        "false_positive_rate_ci_low": fpr_lo,
        "false_positive_rate_ci_high": fpr_hi,
        "mean_risk_score": mrs,
        "mean_risk_score_ci_low": mrs_lo,
        "mean_risk_score_ci_high": mrs_hi,
    }

    by_family = []
    for j, (fam, sub) in enumerate(df.groupby("benchmark_family")):
        fp_v = sub["false_positive"].astype(float).to_numpy()
        rs_v = sub["risk_score"].astype(float).to_numpy()
        f, flo, fhi = _bootstrap_ci(fp_v, n_boot=args.n_boot, seed=100 + j)
        r, rlo, rhi = _bootstrap_ci(rs_v, n_boot=args.n_boot, seed=200 + j)
        by_family.append({
            "benchmark_family": fam,
            "n": len(sub),
            "false_positive_rate": f,
            "false_positive_rate_ci_low": flo,
            "false_positive_rate_ci_high": fhi,
            "mean_risk_score": r,
            "mean_risk_score_ci_low": rlo,
            "mean_risk_score_ci_high": rhi,
        })
    summary["by_family"] = by_family

    by_group = []
    for k, (grp, sub) in enumerate(df.groupby("target_group")):
        fp_v = sub["false_positive"].astype(float).to_numpy()
        rs_v = sub["risk_score"].astype(float).to_numpy()
        f, flo, fhi = _bootstrap_ci(fp_v, n_boot=args.n_boot, seed=300 + k)
        r, rlo, rhi = _bootstrap_ci(rs_v, n_boot=args.n_boot, seed=400 + k)
        by_group.append({
            "target_group": grp,
            "n": len(sub),
            "false_positive_rate": f,
            "false_positive_rate_ci_low": flo,
            "false_positive_rate_ci_high": fhi,
            "mean_risk_score": r,
            "mean_risk_score_ci_low": rlo,
            "mean_risk_score_ci_high": rhi,
        })
    summary["by_group"] = by_group

    Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[ok] wrote {args.out_csv}")
    print(f"[ok] wrote {args.out_json}")
    print(f"[info] FPR={fpr:.4f} [{fpr_lo:.4f},{fpr_hi:.4f}] | mean_risk={mrs:.4f} [{mrs_lo:.4f},{mrs_hi:.4f}]")


if __name__ == "__main__":
    main()

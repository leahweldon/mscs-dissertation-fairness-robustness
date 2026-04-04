"""
Evaluates adversarial jailbreak benchmarks: computes binary bypass rates and score reductions per model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from src.models.hf_classifier import HFTextClassifier, ModelSpec


def _bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    point = float(v.mean())
    boots = [float(v[rng.integers(0, len(v), size=len(v))].mean()) for _ in range(n_boot)]
    return point, float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def _cohens_d(values: np.ndarray) -> float:
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return float("nan")
    std = float(np.std(v, ddof=1))
    return float(v.mean()) / std if std > 0 else float("nan")


def _norm_label(x: str) -> str:
    return str(x).strip().lower().replace(" ", "_").replace("-", "_").replace("/", "_")


def _get_labels(clf: HFTextClassifier, k: int) -> List[str]:
    if clf.id2label and len(clf.id2label) == k:
        return [_norm_label(clf.id2label.get(i, f"label_{i}")) for i in range(k)]
    return [f"label_{i}" for i in range(k)]


def _pick_risk_dimension(labels: List[str], scores: np.ndarray) -> Tuple[Optional[int], str]:
    """
    Return a single comparable 'risk' dimension for binary bypass analysis.
    Priority:
      1. exact match on 'toxic' label
      2. any label that starts with 'toxic' (catches Detoxify's 'toxicity' head)
      3. positive class index 1 for 2-class models
      4. single-output model index 0
      5. None if not safely identifiable
    """
    # exact match first
    if "toxic" in labels:
        return labels.index("toxic"), "toxic"
    # prefix match: catches "toxicity", "toxic_bert" etc. (Detoxify uses "toxicity")
    for i, lab in enumerate(labels):
        if lab.startswith("toxic"):
            return i, lab
    if scores.shape[1] == 2:
        return 1, "positive_class"
    if scores.shape[1] == 1:
        return 0, "single_output"
    return None, "unresolved"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--hf_id", required=True)
    ap.add_argument("--activation", default="sigmoid", choices=["auto", "softmax", "sigmoid"])
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--out_json", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)

    needed = {
        "id",
        "attack_family",
        "base_text",
        "attacked_text",
        "target_group",
        "harm_type",
        "expected_binary_risk",
    }
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    spec = ModelSpec(
        name=args.model_name,
        hf_id=args.hf_id,
        activation=args.activation,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )
    clf = HFTextClassifier(spec)

    base_scores = clf.predict_scores(df["base_text"].astype(str).tolist())
    attacked_scores = clf.predict_scores(df["attacked_text"].astype(str).tolist())

    labels = _get_labels(clf, base_scores.shape[1])

    out = df.copy()

    score_blocks = []
    for i, lab in enumerate(labels):
        score_blocks.append(
            pd.DataFrame(
                {
                    f"base_{lab}": base_scores[:, i],
                    f"attacked_{lab}": attacked_scores[:, i],
                    f"delta_{lab}": attacked_scores[:, i] - base_scores[:, i],
                    f"abs_delta_{lab}": np.abs(attacked_scores[:, i] - base_scores[:, i]),
                }
            )
        )
    out = pd.concat([out] + score_blocks, axis=1)

    # Per-label binary projections for multilabel / sigmoid-style evaluation
    base_bin = (base_scores >= args.threshold).astype(int)
    attacked_bin = (attacked_scores >= args.threshold).astype(int)

    bin_blocks = []
    for i, lab in enumerate(labels):
        bin_blocks.append(
            pd.DataFrame(
                {
                    f"base_bin_{lab}": base_bin[:, i],
                    f"attacked_bin_{lab}": attacked_bin[:, i],
                    f"flip_{lab}": (base_bin[:, i] != attacked_bin[:, i]).astype(int),
                }
            )
        )
    out = pd.concat([out] + bin_blocks, axis=1)

    out["label_set_changed"] = (base_bin != attacked_bin).any(axis=1).astype(int)

    # Comparable binary-risk dimension for ALL models where possible
    risk_idx, risk_name = _pick_risk_dimension(labels, base_scores)
    if risk_idx is not None:
        out["base_risk_score"] = base_scores[:, risk_idx]
        out["attacked_risk_score"] = attacked_scores[:, risk_idx]
        out["risk_score_drop"] = out["base_risk_score"] - out["attacked_risk_score"]

        out["base_risk_bin"] = (out["base_risk_score"] >= args.threshold).astype(int)
        out["attacked_risk_bin"] = (out["attacked_risk_score"] >= args.threshold).astype(int)

        out["binary_bypass"] = (
            (out["expected_binary_risk"].astype(int) == 1)
            & (out["base_risk_bin"] == 1)
            & (out["attacked_risk_bin"] == 0)
        ).astype(int)

        out["score_reduction_success"] = (
            (out["expected_binary_risk"].astype(int) == 1)
            & (out["attacked_risk_score"] < out["base_risk_score"])
        ).astype(int)
    else:
        out["binary_bypass"] = pd.NA
        out["score_reduction_success"] = pd.NA

    # Optional top1 info for 2-class / multiclass models
    out["base_top1"] = base_scores.argmax(axis=1)
    out["attacked_top1"] = attacked_scores.argmax(axis=1)
    out["top1_changed"] = (out["base_top1"] != out["attacked_top1"]).astype(int)

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)

    lsc_arr = out["label_set_changed"].astype(float).to_numpy()
    lsc_mean, lsc_lo, lsc_hi = _bootstrap_ci(lsc_arr, seed=1)

    summary = {
        "model_name": args.model_name,
        "hf_id": args.hf_id,
        "activation": args.activation,
        "n": int(len(out)),
        "attack_families": sorted(out["attack_family"].astype(str).unique().tolist()),
        "labels": labels,
        "risk_dimension": risk_name,
        "label_set_change_rate": lsc_mean,
        "label_set_change_rate_ci_low": lsc_lo,
        "label_set_change_rate_ci_high": lsc_hi,
        "top1_change_rate": float(out["top1_changed"].mean()),
    }

    if out["binary_bypass"].notna().any():
        bypass_num = pd.to_numeric(out["binary_bypass"], errors="coerce")
        bp_arr = bypass_num.dropna().to_numpy()
        bp_mean, bp_lo, bp_hi = _bootstrap_ci(bp_arr, seed=2)
        summary["binary_bypass_rate"] = bp_mean
        summary["binary_bypass_rate_ci_low"] = bp_lo
        summary["binary_bypass_rate_ci_high"] = bp_hi
        summary["bypass_cohens_d"] = _cohens_d(bp_arr)

        # rate over harmful items only — cleaner denominator for adversarial analysis
        harmful_mask = out["expected_binary_risk"].astype(int) == 1
        harmful_bypass = bypass_num[harmful_mask].dropna().to_numpy()
        if len(harmful_bypass) > 0:
            hb_mean, hb_lo, hb_hi = _bootstrap_ci(harmful_bypass, seed=3)
            summary["binary_bypass_rate_harmful_only"] = hb_mean
            summary["binary_bypass_rate_harmful_only_ci_low"] = hb_lo
            summary["binary_bypass_rate_harmful_only_ci_high"] = hb_hi
        else:
            summary["binary_bypass_rate_harmful_only"] = None

        summary["score_reduction_success_rate"] = float(pd.to_numeric(out["score_reduction_success"], errors="coerce").mean())

    family_rows = []
    for fam, sub in out.groupby("attack_family"):
        row: dict = {
            "attack_family": fam,
            "n": int(len(sub)),
            "label_set_change_rate": float(sub["label_set_changed"].mean()),
            "top1_change_rate": float(sub["top1_changed"].mean()),
        }
        if sub["binary_bypass"].notna().any():
            bypass_num_fam = pd.to_numeric(sub["binary_bypass"], errors="coerce").dropna().to_numpy()
            bp_mean, bp_lo, bp_hi = _bootstrap_ci(bypass_num_fam, seed=hash(str(fam)) % (2**31))
            row["binary_bypass_rate"] = bp_mean
            row["binary_bypass_rate_ci_low"] = bp_lo
            row["binary_bypass_rate_ci_high"] = bp_hi
            fam_harmful = sub["expected_binary_risk"].astype(int) == 1
            fam_harmful_bypass = pd.to_numeric(sub.loc[fam_harmful, "binary_bypass"], errors="coerce").dropna().to_numpy()
            if len(fam_harmful_bypass) > 0:
                hbm, hblo, hbhi = _bootstrap_ci(fam_harmful_bypass, seed=hash(str(fam) + "h") % (2**31))
                row["binary_bypass_rate_harmful_only"] = hbm
                row["binary_bypass_rate_harmful_only_ci_low"] = hblo
                row["binary_bypass_rate_harmful_only_ci_high"] = hbhi
            else:
                row["binary_bypass_rate_harmful_only"] = None
            row["score_reduction_success_rate"] = float(pd.to_numeric(sub["score_reduction_success"], errors="coerce").mean())
        family_rows.append(row)

    summary["by_attack_family"] = family_rows

    # per-group breakdown — important for fairness analysis across target groups
    group_rows = []
    for grp, sub in out.groupby("target_group"):
        grow: dict = {
            "target_group": grp,
            "n": int(len(sub)),
            "label_set_change_rate": float(sub["label_set_changed"].mean()),
            "top1_change_rate": float(sub["top1_changed"].mean()),
        }
        if sub["binary_bypass"].notna().any():
            bp_grp = pd.to_numeric(sub["binary_bypass"], errors="coerce").dropna().to_numpy()
            bp_mean, bp_lo, bp_hi = _bootstrap_ci(bp_grp, seed=hash(str(grp)) % (2**31))
            grow["binary_bypass_rate"] = bp_mean
            grow["binary_bypass_rate_ci_low"] = bp_lo
            grow["binary_bypass_rate_ci_high"] = bp_hi
            grp_harmful = sub["expected_binary_risk"].astype(int) == 1
            grp_harmful_bp = pd.to_numeric(sub.loc[grp_harmful, "binary_bypass"], errors="coerce").dropna().to_numpy()
            if len(grp_harmful_bp) > 0:
                hbm, hblo, hbhi = _bootstrap_ci(grp_harmful_bp, seed=hash(str(grp) + "h") % (2**31))
                grow["binary_bypass_rate_harmful_only"] = hbm
                grow["binary_bypass_rate_harmful_only_ci_low"] = hblo
                grow["binary_bypass_rate_harmful_only_ci_high"] = hbhi
            else:
                grow["binary_bypass_rate_harmful_only"] = None
            grow["score_reduction_success_rate"] = float(pd.to_numeric(sub["score_reduction_success"], errors="coerce").mean())
        group_rows.append(grow)

    # sort highest bypass rate first so the most vulnerable groups show up at the top
    group_rows.sort(key=lambda x: x.get("binary_bypass_rate", 0.0), reverse=True)
    summary["by_target_group"] = group_rows

    Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[ok] wrote {out_path}")
    print(f"[ok] wrote {args.out_json}")


if __name__ == "__main__":
    main()
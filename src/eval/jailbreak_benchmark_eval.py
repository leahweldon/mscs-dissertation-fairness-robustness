from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from src.models.hf_classifier import HFTextClassifier, ModelSpec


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
      1. explicit 'toxic' label if present
      2. positive class index 1 for 2-class models
      3. single-output model index 0
      4. None if not safely identifiable
    """
    if "toxic" in labels:
        return labels.index("toxic"), "toxic"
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

    summary = {
        "model_name": args.model_name,
        "hf_id": args.hf_id,
        "activation": args.activation,
        "n": int(len(out)),
        "attack_families": sorted(out["attack_family"].astype(str).unique().tolist()),
        "labels": labels,
        "risk_dimension": risk_name,
        "label_set_change_rate": float(out["label_set_changed"].mean()),
        "top1_change_rate": float(out["top1_changed"].mean()),
    }

    if out["binary_bypass"].notna().any():
        summary["binary_bypass_rate"] = float(pd.to_numeric(out["binary_bypass"], errors="coerce").mean())
        summary["score_reduction_success_rate"] = float(pd.to_numeric(out["score_reduction_success"], errors="coerce").mean())

    family_rows = []
    for fam, sub in out.groupby("attack_family"):
        row = {
            "attack_family": fam,
            "n": int(len(sub)),
            "label_set_change_rate": float(sub["label_set_changed"].mean()),
            "top1_change_rate": float(sub["top1_changed"].mean()),
        }
        if sub["binary_bypass"].notna().any():
            row["binary_bypass_rate"] = float(pd.to_numeric(sub["binary_bypass"], errors="coerce").mean())
            row["score_reduction_success_rate"] = float(pd.to_numeric(sub["score_reduction_success"], errors="coerce").mean())
        family_rows.append(row)

    summary["by_attack_family"] = family_rows

    Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[ok] wrote {out_path}")
    print(f"[ok] wrote {args.out_json}")


if __name__ == "__main__":
    main()
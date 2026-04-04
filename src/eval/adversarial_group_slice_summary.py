"""
Per-group bypass rate summary for adversarial benchmark runs, with bootstrap CIs and Cohen's d.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    """Bootstrap 95% CI on the mean of values."""
    rng = np.random.default_rng(seed)
    n = len(values)
    if n < 2:
        return float("nan"), float("nan")
    boots = [float(values[rng.integers(0, n, size=n)].mean()) for _ in range(n_boot)]
    return float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def _cohens_d(values: np.ndarray) -> float:
    """One-sample Cohen's d vs H0: mean=0."""
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return float("nan")
    std = float(np.std(v, ddof=1))
    return float(v.mean()) / std if std > 0 else float("nan")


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
        row: dict = {
            "target_group": group,
            "n": len(sub),
        }

        if "label_set_changed" in sub.columns:
            arr = pd.to_numeric(sub["label_set_changed"], errors="coerce").dropna().to_numpy()
            row["label_set_change_rate"] = float(arr.mean()) if len(arr) > 0 else float("nan")
            lo, hi = _bootstrap_ci(arr, seed=abs(hash(str(group) + "lsc")) % (2**31))
            row["label_set_change_rate_ci_low"] = lo
            row["label_set_change_rate_ci_high"] = hi

        if "binary_bypass" in sub.columns:
            arr = pd.to_numeric(sub["binary_bypass"], errors="coerce").dropna().to_numpy()
            row["binary_bypass_rate"] = float(arr.mean()) if len(arr) > 0 else float("nan")
            lo, hi = _bootstrap_ci(arr, seed=abs(hash(str(group) + "bp")) % (2**31))
            row["binary_bypass_rate_ci_low"] = lo
            row["binary_bypass_rate_ci_high"] = hi
            row["bypass_cohens_d"] = _cohens_d(arr)

        if "score_reduction_success" in sub.columns:
            arr = pd.to_numeric(sub["score_reduction_success"], errors="coerce").dropna().to_numpy()
            row["score_reduction_success_rate"] = float(arr.mean()) if len(arr) > 0 else float("nan")

        if "base_risk_score" in sub.columns and "attacked_risk_score" in sub.columns:
            base = pd.to_numeric(sub["base_risk_score"], errors="coerce")
            att = pd.to_numeric(sub["attacked_risk_score"], errors="coerce")
            drop = (base - att).dropna().to_numpy()
            row["mean_base_risk_score"] = float(base.mean())
            row["mean_attacked_risk_score"] = float(att.mean())
            row["mean_risk_score_drop"] = float(drop.mean()) if len(drop) > 0 else float("nan")
            lo, hi = _bootstrap_ci(drop, seed=abs(hash(str(group) + "drop")) % (2**31))
            row["risk_score_drop_ci_low"] = lo
            row["risk_score_drop_ci_high"] = hi

        rows.append(row)

    out = pd.DataFrame(rows).sort_values("binary_bypass_rate", ascending=False, na_position="last")
    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)

    print(f"[ok] wrote {out_path}")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

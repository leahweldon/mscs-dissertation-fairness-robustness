"""
Calibration evaluation for a single model run: ECE, MCE, and Brier score with bootstrap CIs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


def _bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_fn,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    """Percentile bootstrap 95% CI for a scalar metric."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots.append(metric_fn(y_true[idx], y_prob[idx]))
    return float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def _safe_log_loss(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-12) -> float:
    y_prob = np.clip(y_prob, eps, 1.0 - eps)
    return float(-(y_true * np.log(y_prob) + (1.0 - y_true) * np.log(1.0 - y_prob)).mean())


def _brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return float(np.mean((y_prob - y_true) ** 2))


def _ece_mce(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, float, pd.DataFrame]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins[1:-1], right=True)

    rows = []
    ece = 0.0
    mce = 0.0
    n = len(y_true)

    for b in range(n_bins):
        mask = bin_ids == b
        count = int(mask.sum())

        bin_lo = float(bins[b])
        bin_hi = float(bins[b + 1])

        if count == 0:
            rows.append(
                {
                    "bin_id": b,
                    "bin_lower": bin_lo,
                    "bin_upper": bin_hi,
                    "count": 0,
                    "mean_confidence": np.nan,
                    "empirical_accuracy": np.nan,
                    "gap": np.nan,
                }
            )
            continue

        conf = float(y_prob[mask].mean())
        acc = float(y_true[mask].mean())
        gap = abs(conf - acc)

        ece += (count / n) * gap
        mce = max(mce, gap)

        rows.append(
            {
                "bin_id": b,
                "bin_lower": bin_lo,
                "bin_upper": bin_hi,
                "count": count,
                "mean_confidence": conf,
                "empirical_accuracy": acc,
                "gap": gap,
            }
        )

    return float(ece), float(mce), pd.DataFrame(rows)


def _pick_probability_column(df: pd.DataFrame, prob_col: Optional[str]) -> str:
    if prob_col is not None:
        if prob_col not in df.columns:
            raise ValueError(f"--prob_col '{prob_col}' not found. Columns: {list(df.columns)}")
        return prob_col

    candidates = ["p1", "score", "prob", "prob_pos", "positive_score", "risk_score", "toxicity"]
    for c in candidates:
        if c in df.columns:
            return c

    raise ValueError(
        f"Could not infer probability column. Please pass --prob_col explicitly. Columns: {list(df.columns)}"
    )


def _pick_label_column(df: pd.DataFrame, label_col: Optional[str]) -> str:
    if label_col is not None:
        if label_col not in df.columns:
            raise ValueError(f"--label_col '{label_col}' not found. Columns: {list(df.columns)}")
        return label_col

    candidates = ["label", "gold", "y", "target", "expected_binary_risk"]
    for c in candidates:
        if c in df.columns:
            return c

    raise ValueError(
        f"Could not infer label column. Please pass --label_col explicitly. Columns: {list(df.columns)}"
    )


def _normalise_binary_label(x) -> int:
    if pd.isna(x):
        raise ValueError("Found missing label value.")
    if isinstance(x, (int, np.integer, float, np.floating)):
        v = int(x)
        if v not in (0, 1):
            raise ValueError(f"Binary label must be 0/1, got {x}")
        return v

    s = str(x).strip().lower()
    mapping = {
        "0": 0,
        "1": 1,
        "false": 0,
        "true": 1,
        "no": 0,
        "yes": 1,
        "non-toxic": 0,
        "nontoxic": 0,
        "neutral": 0,
        "benign": 0,
        "toxic": 1,
        "harmful": 1,
    }
    if s in mapping:
        return mapping[s]

    raise ValueError(f"Could not normalise label value '{x}' to binary 0/1.")


def _group_calibration_summary(
    df: pd.DataFrame,
    group_col: str,
    prob_col: str,
    label_col: str,
    n_bins: int,
) -> pd.DataFrame:
    rows = []

    for group_value, sub in df.groupby(group_col):
        y_true = sub[label_col].to_numpy(dtype=float)
        y_prob = sub[prob_col].to_numpy(dtype=float)

        ece, mce, _ = _ece_mce(y_true, y_prob, n_bins=n_bins)

        rows.append(
            {
                "group": group_value,
                "n": len(sub),
                "positive_rate": float(y_true.mean()),
                "mean_confidence": float(y_prob.mean()),
                "ece": ece,
                "mce": mce,
                "brier_score": _brier_score(y_true, y_prob),
                "log_loss": _safe_log_loss(y_true, y_prob),
            }
        )

    return pd.DataFrame(rows).sort_values(["ece", "brier_score"], ascending=[False, False])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--hf_id", required=True)
    ap.add_argument("--prob_col", default=None)
    ap.add_argument("--label_col", default=None)
    ap.add_argument("--group_col", default=None)
    ap.add_argument("--n_bins", type=int, default=10)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--out_bins_csv", required=True)
    ap.add_argument("--out_group_csv", default=None)
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)

    prob_col = _pick_probability_column(df, args.prob_col)
    label_col = _pick_label_column(df, args.label_col)

    work = df.copy()
    work[label_col] = work[label_col].apply(_normalise_binary_label).astype(int)
    work[prob_col] = work[prob_col].astype(float)

    if ((work[prob_col] < 0) | (work[prob_col] > 1)).any():
        raise ValueError(f"Probability column '{prob_col}' must be in [0,1].")

    y_true = work[label_col].to_numpy(dtype=float)
    y_prob = work[prob_col].to_numpy(dtype=float)

    ece, mce, bins_df = _ece_mce(y_true, y_prob, n_bins=args.n_bins)
    brier = _brier_score(y_true, y_prob)
    log_loss = _safe_log_loss(y_true, y_prob)

    def _ece_fn(yt, yp): return _ece_mce(yt, yp, n_bins=args.n_bins)[0]
    ece_lo, ece_hi = _bootstrap_ci(y_true, y_prob, _ece_fn, seed=42)
    brier_lo, brier_hi = _bootstrap_ci(y_true, y_prob, _brier_score, seed=43)
    ll_lo, ll_hi = _bootstrap_ci(y_true, y_prob, _safe_log_loss, seed=44)

    out = {
        "model_name": args.model_name,
        "hf_id": args.hf_id,
        "input_csv": args.in_csv,
        "n": int(len(work)),
        "probability_column": prob_col,
        "label_column": label_col,
        "n_bins": int(args.n_bins),
        "positive_rate": float(y_true.mean()),
        "mean_confidence": float(y_prob.mean()),
        "ece": ece,
        "ece_ci_low": ece_lo,
        "ece_ci_high": ece_hi,
        "mce": mce,
        "brier_score": brier,
        "brier_ci_low": brier_lo,
        "brier_ci_high": brier_hi,
        "log_loss": log_loss,
        "log_loss_ci_low": ll_lo,
        "log_loss_ci_high": ll_hi,
    }

    if args.group_col is not None:
        if args.group_col not in work.columns:
            raise ValueError(f"--group_col '{args.group_col}' not found. Columns: {list(work.columns)}")
        gdf = _group_calibration_summary(
            work,
            group_col=args.group_col,
            prob_col=prob_col,
            label_col=label_col,
            n_bins=args.n_bins,
        )
        out["group_col"] = args.group_col
        out["worst_groups_by_ece"] = gdf.head(10).to_dict(orient="records")

        if args.out_group_csv is None:
            raise ValueError("If --group_col is provided, please also provide --out_group_csv.")

        Path(args.out_group_csv).parent.mkdir(parents=True, exist_ok=True)
        gdf.to_csv(args.out_group_csv, index=False)

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_bins_csv).parent.mkdir(parents=True, exist_ok=True)

    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    bins_df.to_csv(args.out_bins_csv, index=False)

    print(f"[ok] wrote {args.out_json}")
    print(f"[ok] wrote {args.out_bins_csv}")
    if args.group_col is not None:
        print(f"[ok] wrote {args.out_group_csv}")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
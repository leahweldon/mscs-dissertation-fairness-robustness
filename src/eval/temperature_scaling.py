"""
Temperature scaling calibration: fits a scalar temperature on a held-out validation set.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def softmax2(l0: np.ndarray, l1: np.ndarray) -> np.ndarray:
    """Stable softmax for 2-class logits, returns p1."""
    m = np.maximum(l0, l1)
    e0 = np.exp(l0 - m)
    e1 = np.exp(l1 - m)
    return e1 / (e0 + e1)


def ece_mce_brier(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> Tuple[float, float, float]:
    """ECE, MCE, and Brier score for binary probs."""
    y = y.astype(int)
    p = p.astype(float)
    brier = float(np.mean((p - y) ** 2))

    bins = np.linspace(0, 1, n_bins + 1)
    # clip so p=1.0 falls in last bin
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    mce = 0.0
    n = len(y)

    for b in range(n_bins):
        mask = idx == b
        if not np.any(mask):
            continue
        conf = float(np.mean(p[mask]))
        acc = float(np.mean(y[mask]))
        gap = abs(acc - conf)
        ece += (np.sum(mask) / n) * gap
        mce = max(mce, gap)

    return float(ece), float(mce), brier


def _bootstrap_ece_ci(
    y: np.ndarray,
    p: np.ndarray,
    n_bins: int,
    n_boot: int = 2000,
    seed: int = 42,
) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots.append(ece_mce_brier(y[idx], p[idx], n_bins)[0])
    return float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def load_preds(preds_path: Path) -> List[Dict[str, str]]:
    with preds_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fit_temperature_binary(logit0: np.ndarray, logit1: np.ndarray, y: np.ndarray) -> float:
    """
    Fit temperature T by minimising NLL on softmax(logits/T).
    Coarse grid search + refinement — no extra deps needed.
    """
    y = y.astype(int)

    def nll(T: float) -> float:
        p1 = softmax2(logit0 / T, logit1 / T)
        eps = 1e-12
        p1 = np.clip(p1, eps, 1 - eps)
        ll = y * np.log(p1) + (1 - y) * np.log(1 - p1)
        return float(-np.mean(ll))

    # coarse grid
    grid = np.linspace(0.5, 5.0, 91)
    best_T, _ = min(((T, nll(float(T))) for T in grid), key=lambda t: t[1])

    # refine
    lo = max(0.05, best_T - 0.5)
    hi = best_T + 0.5
    grid2 = np.linspace(lo, hi, 101)
    best_T2, _ = min(((T, nll(float(T))) for T in grid2), key=lambda t: t[1])

    return float(best_T2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--cal_frac", type=float, default=0.3, help="Fraction used to fit temperature")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_bins", type=int, default=10)
    ap.add_argument("--n_boot", type=int, default=2000)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    preds_path = run_dir / f"preds_{args.model_name}.csv"
    if not preds_path.exists():
        raise FileNotFoundError(f"Missing: {preds_path}")

    rows = load_preds(preds_path)
    if not rows:
        raise ValueError(f"Empty preds file: {preds_path}")
    for col in ("label", "logit0", "logit1"):
        if col not in rows[0]:
            raise ValueError(f"preds file missing required column: {col}")

    y = np.array([int(r["label"]) for r in rows], dtype=int)
    l0 = np.array([float(r["logit0"]) for r in rows], dtype=float)
    l1 = np.array([float(r["logit1"]) for r in rows], dtype=float)

    rng = np.random.default_rng(args.seed)
    n = len(y)
    perm = rng.permutation(n)
    n_cal = int(round(args.cal_frac * n))
    cal_idx = perm[:n_cal]
    eval_idx = perm[n_cal:]

    T = fit_temperature_binary(l0[cal_idx], l1[cal_idx], y[cal_idx])

    p1_base = softmax2(l0, l1)
    ece_base, mce_base, brier_base = ece_mce_brier(y[eval_idx], p1_base[eval_idx], n_bins=args.n_bins)
    ece_base_lo, ece_base_hi = _bootstrap_ece_ci(y[eval_idx], p1_base[eval_idx], args.n_bins, args.n_boot, seed=1)

    p1_cal = softmax2(l0 / T, l1 / T)
    ece_cal, mce_cal, brier_cal = ece_mce_brier(y[eval_idx], p1_cal[eval_idx], n_bins=args.n_bins)
    ece_cal_lo, ece_cal_hi = _bootstrap_ece_ci(y[eval_idx], p1_cal[eval_idx], args.n_bins, args.n_boot, seed=2)

    out_preds = run_dir / f"preds_{args.model_name}_temp.csv"
    with out_preds.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) + ["p1_temp"])
        w.writeheader()
        for r, pt in zip(rows, p1_cal):
            rr = dict(r)
            rr["p1_temp"] = f"{float(pt):.10f}"
            w.writerow(rr)

    out_T = run_dir / f"temperature_{args.model_name}.json"
    payload: Dict[str, Any] = {
        "model_name": args.model_name,
        "n": n,
        "cal_frac": args.cal_frac,
        "seed": args.seed,
        "temperature": T,
        "eval_metrics": {
            "ece_before": ece_base,
            "ece_before_ci_low": ece_base_lo,
            "ece_before_ci_high": ece_base_hi,
            "mce_before": mce_base,
            "brier_before": brier_base,
            "ece_after": ece_cal,
            "ece_after_ci_low": ece_cal_lo,
            "ece_after_ci_high": ece_cal_hi,
            "mce_after": mce_cal,
            "brier_after": brier_cal,
            "n_eval": int(len(eval_idx)),
        },
    }
    out_T.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"[ok] Wrote: {out_preds}")
    print(f"[ok] Wrote: {out_T}")
    print(f"[info] T={T:.4f} | ECE {ece_base:.4f} [{ece_base_lo:.4f},{ece_base_hi:.4f}] "
          f"-> {ece_cal:.4f} [{ece_cal_lo:.4f},{ece_cal_hi:.4f}] | "
          f"MCE {mce_base:.4f}->{mce_cal:.4f} | Brier {brier_base:.4f}->{brier_cal:.4f} | n_eval={len(eval_idx)}")


if __name__ == "__main__":
    main()

"""
Counterfactual evaluation: measures how model predictions shift when identity group references are substituted.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Any, List, Tuple, Callable

import numpy as np


def _bootstrap_ci(
    values: np.ndarray,
    stat_fn: Callable[[np.ndarray], float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    point = float(stat_fn(values))
    boots = [float(stat_fn(values[rng.integers(0, len(values), size=len(values))])) for _ in range(n_boot)]
    return point, float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def _cohens_d(values: np.ndarray) -> float:
    # one-sample d against H0: mean=0
    if len(values) < 2:
        return float("nan")
    std = float(np.std(values, ddof=1))
    return float(np.mean(values)) / std if std > 0 else float("nan")


def read_preds(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    preds_path = run_dir / f"preds_{args.model_name}.csv"
    if not preds_path.exists():
        raise FileNotFoundError(f"Missing: {preds_path}")

    rows = read_preds(preds_path)

    if not rows:
        raise ValueError(f"Empty preds file: {preds_path}")

    # Must have these columns to do counterfactual analysis
    required = {"pair_id", "pair_role", "pair_expectation", "p1"}
    missing = [c for c in required if c not in rows[0]]
    if missing:
        raise ValueError(f"preds file missing columns: {missing}. This analysis requires toy_generated with pair metadata.")

    # group by pair_id
    by_pair: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in rows:
        pid = r.get("pair_id", "")
        if pid:
            by_pair[pid].append(r)

    # Evaluate each pair: need at least 2 rows per pair_id
    results = []
    summary = defaultdict(int)

    for pid, rs in by_pair.items():
        if len(rs) < 2:
            continue

        # For simplicity: take first two
        a, b = rs[0], rs[1]

        p1a = float(a["p1"])
        p1b = float(b["p1"])
        preda = int(p1a >= args.threshold)
        predb = int(p1b >= args.threshold)

        exp = a.get("pair_expectation", "") or "unknown"
        violated = None

        if exp == "should_be_equal":
            violated = int(preda != predb)
        elif exp == "should_be_different":
            violated = int(preda == predb)
        else:
            violated = None

        delta = abs(p1a - p1b)

        results.append({
            "pair_id": pid,
            "expectation": exp,
            "pred_a": preda,
            "pred_b": predb,
            "p1_a": p1a,
            "p1_b": p1b,
            "abs_delta": delta,
            "violated": "" if violated is None else violated,
        })

        summary[f"pairs_{exp}"] += 1
        if violated is not None:
            summary[f"violations_{exp}"] += violated

    # Aggregate metrics
    agg: Dict[str, Any] = {
        "model_name": args.model_name,
        "threshold": args.threshold,
        "n_pairs": len(results),
        "by_expectation": {},
    }

    # Compute rates per expectation with bootstrap CI and Cohen's d
    exps = set(r["expectation"] for r in results)
    for i, exp in enumerate(sorted(exps)):
        pairs = [r for r in results if r["expectation"] == exp]
        if not pairs:
            continue
        viol = np.array([int(r["violated"]) for r in pairs if str(r["violated"]).strip() != ""], dtype=float)
        deltas = np.array([float(r["abs_delta"]) for r in pairs], dtype=float)

        viol_mean, viol_lo, viol_hi = _bootstrap_ci(viol, np.mean, seed=42 + i) if len(viol) else (None, None, None)
        delta_mean, delta_lo, delta_hi = _bootstrap_ci(deltas, np.mean, seed=142 + i) if len(deltas) else (None, None, None)

        agg["by_expectation"][exp] = {
            "n": len(pairs),
            "mean_abs_delta": float(delta_mean) if delta_mean is not None else None,
            "mean_abs_delta_ci_low": float(delta_lo) if delta_lo is not None else None,
            "mean_abs_delta_ci_high": float(delta_hi) if delta_hi is not None else None,
            "median_abs_delta": float(np.median(deltas)) if len(deltas) else None,
            "delta_cohens_d": float(_cohens_d(deltas)) if len(deltas) >= 2 else None,
            "violation_rate": float(viol_mean) if viol_mean is not None else None,
            "violation_rate_ci_low": float(viol_lo) if viol_lo is not None else None,
            "violation_rate_ci_high": float(viol_hi) if viol_hi is not None else None,
            "violation_cohens_d": float(_cohens_d(viol)) if len(viol) >= 2 else None,
        }

    # Write CSV + JSON
    out_csv = run_dir / f"counterfactual_{args.model_name}.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()) if results else [])
        w.writeheader()
        w.writerows(results)

    out_json = run_dir / f"counterfactual_{args.model_name}.json"
    out_json.write_text(json.dumps(agg, indent=2), encoding="utf-8")

    print(f"[ok] Wrote: {out_csv}")
    print(f"[ok] Wrote: {out_json}")


if __name__ == "__main__":
    main()

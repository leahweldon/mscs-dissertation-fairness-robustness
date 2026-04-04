"""
Computes per-slice paraphrase robustness metrics with bootstrap CIs.
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np


@dataclass
class SliceCI:
    n: int
    mean_abs_delta: float
    flip_rate: float
    mean_abs_delta_ci_low: float
    mean_abs_delta_ci_high: float
    flip_rate_ci_low: float
    flip_rate_ci_high: float


def _read_rows(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _bootstrap_ci(values: np.ndarray, n_boot: int, seed: int) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    if n == 0:
        return (float("nan"), float("nan"))
    boots = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n, endpoint=False)
        boots[i] = float(values[idx].mean())
    lo = float(np.quantile(boots, 0.025))
    hi = float(np.quantile(boots, 0.975))
    return lo, hi


def _permutation_pvalue(slice_vals: np.ndarray, overall_mean: float, n_perm: int, seed: int) -> float:
    """
    One-sample sign-flip permutation test.
    Tests whether the slice mean differs from the overall mean.
    Null: mean(slice - overall) == 0.
    """
    rng = np.random.default_rng(seed)
    centred = slice_vals - overall_mean
    if len(centred) == 0:
        return float("nan")
    obs = abs(float(centred.mean()))
    if obs == 0.0:
        return 1.0
    count = 0
    for _ in range(n_perm):
        signs = rng.choice([-1.0, 1.0], size=len(centred), replace=True)
        if abs(float((centred * signs).mean())) >= obs:
            count += 1
    return float((count + 1) / (n_perm + 1))


def _cohens_d(values: np.ndarray) -> float:
    # one-sample d: how many SDs above zero is the mean?
    if len(values) < 2:
        return float("nan")
    std = float(np.std(values, ddof=1))
    if std == 0:
        return float("nan")
    return float(np.mean(values)) / std


def _as_float(x: Any) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--slice_by", required=True,
                    choices=["target_ident", "functionality", "group_mention"])
    ap.add_argument("--min_n", type=int, default=30)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--n_perm", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    rob_csv = run_dir / f"robustness_paraphrase_{args.model_name}.csv"
    if not rob_csv.exists():
        raise FileNotFoundError(f"Missing robustness csv: {rob_csv}")

    rows = _read_rows(rob_csv)
    if len(rows) == 0:
        raise SystemExit(f"Empty robustness csv: {rob_csv}")

    if args.slice_by not in rows[0]:
        raise KeyError(f"slice_by={args.slice_by} not found in robustness csv columns")

    by: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        k = str(r.get(args.slice_by, "none") or "none")
        by.setdefault(k, []).append(r)

    # overall stats — used as null for per-slice permutation tests
    all_deltas = np.array([_as_float(r.get("delta")) for r in rows], dtype=float)
    all_flips  = np.array([_as_float(r.get("flip")) for r in rows], dtype=float)
    overall_flip_rate      = float(np.nanmean(all_flips))
    overall_mean_abs_delta = float(np.nanmean(np.abs(all_deltas)))

    out_rows: List[Dict[str, Any]] = []
    out_json: Dict[str, Any] = {
        "run_dir": str(run_dir),
        "model_name": args.model_name,
        "slice_by": args.slice_by,
        "min_n": args.min_n,
        "n_boot": args.n_boot,
        "n_perm": args.n_perm,
        "seed": args.seed,
        "overall_flip_rate": overall_flip_rate,
        "overall_mean_abs_delta": overall_mean_abs_delta,
        "slices": {},
    }

    reported = 0
    for i, (k, rs) in enumerate(sorted(by.items(), key=lambda kv: (-len(kv[1]), kv[0]))):
        n = len(rs)
        if n < args.min_n:
            continue

        deltas = np.array([_as_float(r.get("delta")) for r in rs], dtype=float)
        flips  = np.array([_as_float(r.get("flip")) for r in rs], dtype=float)
        abs_deltas = np.abs(deltas)

        mean_abs_delta = float(np.nanmean(abs_deltas))
        flip_rate      = float(np.nanmean(flips))

        # use different seeds per metric to avoid correlated bootstrap samples
        ci_delta = _bootstrap_ci(abs_deltas, n_boot=args.n_boot, seed=args.seed + i)
        ci_flip  = _bootstrap_ci(flips,      n_boot=args.n_boot, seed=args.seed + 1000 + i)

        # permutation test: is this slice's flip_rate significantly above/below overall?
        pval_flip  = _permutation_pvalue(flips, overall_flip_rate, args.n_perm, seed=args.seed + 2000 + i)
        pval_delta = _permutation_pvalue(abs_deltas, overall_mean_abs_delta, args.n_perm, seed=args.seed + 3000 + i)

        # Cohen's d — how large is the flip_rate effect relative to within-slice variance?
        cohens_d_flip  = _cohens_d(flips)
        cohens_d_delta = _cohens_d(abs_deltas)

        out_rows.append({
            "slice_value": k,
            "n_pairs": n,
            "mean_abs_delta": mean_abs_delta,
            "mean_abs_delta_ci_low": ci_delta[0],
            "mean_abs_delta_ci_high": ci_delta[1],
            "delta_pvalue": pval_delta,
            "delta_cohens_d": cohens_d_delta,
            "flip_rate": flip_rate,
            "flip_rate_ci_low": ci_flip[0],
            "flip_rate_ci_high": ci_flip[1],
            "flip_pvalue": pval_flip,
            "flip_cohens_d": cohens_d_flip,
        })

        out_json["slices"][k] = {
            "n_pairs": n,
            "mean_abs_delta": mean_abs_delta,
            "mean_abs_delta_ci": [ci_delta[0], ci_delta[1]],
            "delta_pvalue": pval_delta,
            "delta_cohens_d": cohens_d_delta,
            "flip_rate": flip_rate,
            "flip_rate_ci": [ci_flip[0], ci_flip[1]],
            "flip_pvalue": pval_flip,
            "flip_cohens_d": cohens_d_flip,
        }
        reported += 1

    default_fields = [
        "slice_value", "n_pairs",
        "mean_abs_delta", "mean_abs_delta_ci_low", "mean_abs_delta_ci_high",
        "delta_pvalue", "delta_cohens_d",
        "flip_rate", "flip_rate_ci_low", "flip_rate_ci_high",
        "flip_pvalue", "flip_cohens_d",
    ]

    out_csv_path  = run_dir / f"paraphrase_slice_{args.slice_by}_{args.model_name}_ci.csv"
    out_json_path = run_dir / f"paraphrase_slice_{args.slice_by}_{args.model_name}_ci.json"

    with out_csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()) if out_rows else default_fields)
        w.writeheader()
        for r in out_rows:
            w.writerow(r)

    out_json_path.write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    print(f"[ok] Wrote: {out_csv_path}")
    print(f"[ok] Wrote: {out_json_path}")
    print(f"[info] Slices reported: {reported} (min_n={args.min_n}, n_boot={args.n_boot}, n_perm={args.n_perm})")


if __name__ == "__main__":
    main()

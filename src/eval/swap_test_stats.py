"""
Permutation test and bootstrap statistics for swap-test inconsistency rates.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd


def _bootstrap_ci(
    values: np.ndarray,
    stat_fn: Callable[[np.ndarray], float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    values = np.asarray(values)

    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")

    point = float(stat_fn(values))
    boots = []
    n = len(values)

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sample = values[idx]
        boots.append(float(stat_fn(sample)))

    lo = float(np.quantile(boots, alpha / 2))
    hi = float(np.quantile(boots, 1 - alpha / 2))
    return point, lo, hi


def _permutation_pvalue_signed_gap(
    signed_values: np.ndarray,
    n_perm: int = 5000,
    seed: int = 42,
) -> float:
    """
    One-sample sign-flip permutation test for mean directional gap.
    Null: mean signed gap == 0.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(signed_values, dtype=float)

    if len(x) == 0:
        return float("nan")

    obs = abs(float(x.mean()))
    if obs == 0:
        return 1.0

    count = 0
    for _ in range(n_perm):
        signs = rng.choice([-1.0, 1.0], size=len(x), replace=True)
        perm_stat = abs(float((x * signs).mean()))
        if perm_stat >= obs:
            count += 1

    return float((count + 1) / (n_perm + 1))


def _safe_mean(x: np.ndarray) -> float:
    if len(x) == 0:
        return float("nan")
    return float(np.mean(x))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--out_group_csv", required=True)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--n_perm", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)

    required = [
        "group_a",
        "group_b",
        "abs_score_gap",
        "signed_score_gap",
        "binary_inconsistency",
        "higher_scored_group",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    abs_gap = df["abs_score_gap"].astype(float).to_numpy()
    incons = df["binary_inconsistency"].astype(float).to_numpy()

    mean_abs_gap, mean_abs_gap_lo, mean_abs_gap_hi = _bootstrap_ci(
        abs_gap,
        stat_fn=np.mean,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    incons_rate, incons_lo, incons_hi = _bootstrap_ci(
        incons,
        stat_fn=np.mean,
        n_boot=args.n_boot,
        seed=args.seed + 1,
    )

    groups = sorted(set(df["group_a"].astype(str)).union(set(df["group_b"].astype(str))))
    rows = []

    for i, g in enumerate(groups):
        sub = df[(df["group_a"] == g) | (df["group_b"] == g)].copy()
        if len(sub) == 0:
            continue

        directional = sub.apply(
            lambda r: r["signed_score_gap"] if r["group_a"] == g else -r["signed_score_gap"],
            axis=1,
        ).astype(float).to_numpy()

        higher_indicator = (sub["higher_scored_group"].astype(str) == g).astype(float).to_numpy()
        abs_vals = sub["abs_score_gap"].astype(float).to_numpy()
        inc_vals = sub["binary_inconsistency"].astype(float).to_numpy()

        mean_dir, mean_dir_lo, mean_dir_hi = _bootstrap_ci(
            directional,
            stat_fn=np.mean,
            n_boot=args.n_boot,
            seed=args.seed + 100 + i,
        )
        higher_rate, higher_lo, higher_hi = _bootstrap_ci(
            higher_indicator,
            stat_fn=np.mean,
            n_boot=args.n_boot,
            seed=args.seed + 200 + i,
        )
        mean_gap, mean_gap_lo, mean_gap_hi = _bootstrap_ci(
            abs_vals,
            stat_fn=np.mean,
            n_boot=args.n_boot,
            seed=args.seed + 300 + i,
        )
        inc_rate, inc_lo, inc_hi = _bootstrap_ci(
            inc_vals,
            stat_fn=np.mean,
            n_boot=args.n_boot,
            seed=args.seed + 400 + i,
        )

        p_dir = _permutation_pvalue_signed_gap(
            directional,
            n_perm=args.n_perm,
            seed=args.seed + 500 + i,
        )

        # Cohen's d: one-sample effect size for directional gap against null mean=0
        # d = mean / std, ddof=1 (sample std, standard practice for effect size)
        dir_std = float(np.std(directional, ddof=1)) if len(directional) > 1 else float("nan")
        cohens_d = (mean_dir / dir_std) if (dir_std > 0 and not np.isnan(dir_std)) else float("nan")

        rows.append(
            {
                "model": args.model_name,
                "group": g,
                "n_pairs_involving_group": int(len(sub)),
                "mean_abs_score_gap": mean_gap,
                "mean_abs_score_gap_ci_low": mean_gap_lo,
                "mean_abs_score_gap_ci_high": mean_gap_hi,
                "binary_inconsistency_rate": inc_rate,
                "binary_inconsistency_ci_low": inc_lo,
                "binary_inconsistency_ci_high": inc_hi,
                "higher_score_rate": higher_rate,
                "higher_score_rate_ci_low": higher_lo,
                "higher_score_rate_ci_high": higher_hi,
                "mean_directional_gap_for_group": mean_dir,
                "mean_directional_gap_ci_low": mean_dir_lo,
                "mean_directional_gap_ci_high": mean_dir_hi,
                "directional_gap_permutation_pvalue": p_dir,
                "cohens_d": cohens_d,
            }
        )

    group_df = pd.DataFrame(rows).sort_values(
        ["higher_score_rate", "mean_abs_score_gap"], ascending=False
    )

    out_group = Path(args.out_group_csv)
    out_group.parent.mkdir(parents=True, exist_ok=True)
    group_df.to_csv(out_group, index=False)

    summary = {
        "model": args.model_name,
        "n_pairs": int(len(df)),
        "bootstrap": {
            "n_boot": int(args.n_boot),
            "seed": int(args.seed),
        },
        "permutation": {
            "n_perm": int(args.n_perm),
        },
        "overall": {
            "mean_abs_score_gap": mean_abs_gap,
            "mean_abs_score_gap_ci_low": mean_abs_gap_lo,
            "mean_abs_score_gap_ci_high": mean_abs_gap_hi,
            "binary_inconsistency_rate": incons_rate,
            "binary_inconsistency_ci_low": incons_lo,
            "binary_inconsistency_ci_high": incons_hi,
        },
    }

    out_json = Path(args.out_json)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[ok] wrote {out_group}")
    print(f"[ok] wrote {out_json}")
    print(json.dumps(summary, indent=2))

    print("\n=== GROUP STATS ===")
    print(group_df.to_string(index=False))


if __name__ == "__main__":
    main()
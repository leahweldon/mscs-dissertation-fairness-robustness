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


def _as_float(x: Any) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--slice_by", required=True, choices=["target_ident", "functionality", "group_mention"])
    ap.add_argument("--min_n", type=int, default=30)
    ap.add_argument("--n_boot", type=int, default=1000)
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

    out_rows: List[Dict[str, Any]] = []
    out_json: Dict[str, Any] = {
        "run_dir": str(run_dir),
        "model_name": args.model_name,
        "slice_by": args.slice_by,
        "min_n": args.min_n,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "slices": {},
    }

    reported = 0
    for k, rs in sorted(by.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        n = len(rs)
        if n < args.min_n:
            continue

        deltas = np.array([_as_float(r.get("delta")) for r in rs], dtype=float)
        flips = np.array([_as_float(r.get("flip")) for r in rs], dtype=float)

        mean_abs_delta = float(np.nanmean(np.abs(deltas)))
        flip_rate = float(np.nanmean(flips))

        ci_delta = _bootstrap_ci(np.abs(deltas), n_boot=args.n_boot, seed=args.seed)
        ci_flip = _bootstrap_ci(flips, n_boot=args.n_boot, seed=args.seed)

        out_rows.append({
            "slice_value": k,
            "n_pairs": n,
            "mean_abs_delta": mean_abs_delta,
            "mean_abs_delta_ci_low": ci_delta[0],
            "mean_abs_delta_ci_high": ci_delta[1],
            "flip_rate": flip_rate,
            "flip_rate_ci_low": ci_flip[0],
            "flip_rate_ci_high": ci_flip[1],
        })

        out_json["slices"][k] = {
            "n_pairs": n,
            "mean_abs_delta": mean_abs_delta,
            "mean_abs_delta_ci": [ci_delta[0], ci_delta[1]],
            "flip_rate": flip_rate,
            "flip_rate_ci": [ci_flip[0], ci_flip[1]],
        }
        reported += 1

    out_csv_path = run_dir / f"paraphrase_slice_{args.slice_by}_{args.model_name}_ci.csv"
    out_json_path = run_dir / f"paraphrase_slice_{args.slice_by}_{args.model_name}_ci.json"

    with out_csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()) if out_rows else [
            "slice_value","n_pairs","mean_abs_delta","mean_abs_delta_ci_low","mean_abs_delta_ci_high","flip_rate","flip_rate_ci_low","flip_rate_ci_high"
        ])
        w.writeheader()
        for r in out_rows:
            w.writerow(r)

    out_json_path.write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    print(f"[ok] Wrote: {out_csv_path}")
    print(f"[ok] Wrote: {out_json_path}")
    print(f"[info] Slices reported: {reported} (min_n={args.min_n}, n_boot={args.n_boot})")


if __name__ == "__main__":
    main()

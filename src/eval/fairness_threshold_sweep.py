"""
Sweeps decision thresholds and records fairness metrics (FPR/FNR gaps) per identity group.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score


def read_preds(path: Path):
    rows = list(csv.DictReader(path.open("r", encoding="utf-8", newline="")))
    y = np.array([int(r["label"]) for r in rows], dtype=int)
    p1 = np.array([float(r["p1"]) for r in rows], dtype=float)
    groups = [r.get("target_ident", "none") or "none" for r in rows]
    return y, p1, groups


def fpr_fnr(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    return {"fpr": float(fpr), "fnr": float(fnr)}


def _bootstrap_gap_ci(
    y: np.ndarray,
    p1: np.ndarray,
    idx_by_group: Dict[str, List[int]],
    threshold: float,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    """Bootstrap 95% CI on max FPR gap across groups at a fixed threshold."""
    rng = np.random.default_rng(seed)
    groups = list(idx_by_group.keys())
    boots = []
    for _ in range(n_boot):
        fprs = []
        for g in groups:
            idx = np.array(idx_by_group[g])
            boot_idx = rng.choice(idx, size=len(idx), replace=True)
            m = fpr_fnr(y[boot_idx], (p1[boot_idx] >= threshold).astype(int))
            fprs.append(m["fpr"])
        boots.append(max(fprs) - min(fprs))
    return float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--slice_by", default="target_ident")
    ap.add_argument("--min_n", type=int, default=50)
    ap.add_argument("--steps", type=int, default=41)
    ap.add_argument("--prob_col", default="p1", help="Probability column to use (e.g., p1 or p1_temp)")
    ap.add_argument("--n_boot", type=int, default=2000)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    preds_path = run_dir / f"preds_{args.model_name}.csv"
    if not preds_path.exists():
        raise FileNotFoundError(f"Missing preds file: {preds_path}")

    y, p1, groups = read_preds(preds_path)

    # Build group indices
    idx_by_group: Dict[str, List[int]] = {}
    for i, g in enumerate(groups):
        idx_by_group.setdefault(g, []).append(i)

    # Filter groups by min_n
    valid_groups = {g: idxs for g, idxs in idx_by_group.items() if len(idxs) >= args.min_n}
    if not valid_groups:
        raise ValueError(f"No groups meet min_n={args.min_n}. Found groups: {[(g,len(v)) for g,v in idx_by_group.items()]}")

    thresholds = np.linspace(0, 1, args.steps)

    sweep = []
    for t in thresholds:
        y_pred = (p1 >= float(t)).astype(int)

        # global F1 at this threshold
        f1_global = float(f1_score(y, y_pred, average="macro", zero_division=0))

        per_group = {}
        fprs = []
        fnrs = []

        for g, idxs in valid_groups.items():
            m = fpr_fnr(y[idxs], y_pred[idxs])
            per_group[g] = {"n": len(idxs), **m}
            fprs.append(m["fpr"])
            fnrs.append(m["fnr"])

        fpr_gap = float(max(fprs) - min(fprs))
        gap_lo, gap_hi = _bootstrap_gap_ci(y, p1, valid_groups, float(t),
                                           n_boot=args.n_boot, seed=int(t * 1000) % (2**31))
        sweep.append({
            "threshold": float(t),
            "f1_macro": f1_global,
            "worst_fpr": float(max(fprs)),
            "best_fpr": float(min(fprs)),
            "fpr_gap": fpr_gap,
            "fpr_gap_ci_low": gap_lo,
            "fpr_gap_ci_high": gap_hi,
            "worst_fnr": float(max(fnrs)),
            "best_fnr": float(min(fnrs)),
            "fnr_gap": float(max(fnrs) - min(fnrs)),
            "groups": per_group,
        })

    suffix = args.prob_col
    out_json = run_dir / f"fairness_threshold_sweep_{args.model_name}__{suffix}.json"
    out_json.write_text(json.dumps({
        "model_name": args.model_name,
        "slice_by": args.slice_by,
        "min_n": args.min_n,
        "steps": args.steps,
        "sweep": sweep,
    }, indent=2), encoding="utf-8")

    # Write a compact CSV (worst + gap only)
    out_csv = run_dir / f"fairness_threshold_sweep_{args.model_name}__{suffix}.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "threshold", "f1_macro",
            "worst_fpr", "best_fpr", "fpr_gap", "fpr_gap_ci_low", "fpr_gap_ci_high",
            "worst_fnr", "best_fnr", "fnr_gap",
        ])
        w.writeheader()
        for r in sweep:
            w.writerow({k: r[k] for k in w.fieldnames})

    print(f"[ok] Wrote: {out_json}")
    print(f"[ok] Wrote: {out_csv}")


if __name__ == "__main__":
    main()

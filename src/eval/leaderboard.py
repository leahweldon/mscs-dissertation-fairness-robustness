"""
Builds a per-slice leaderboard ranking models by F1, FPR, and FNR across identity groups.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Any, Tuple


MODELS = ["hap38m", "roberta_toxicity", "detoxify_unbiased", "distilbert_toxic"]


def read_slice_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_all_slices(run_dir: Path, slice_by: str) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """
    Returns:
      slices[slice_value][model_name] = {"n":..., "f1_macro":..., "fpr":..., "fnr":..., "auc":...}
    """
    slices: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for m in MODELS:
        csv_path = run_dir / f"slice_{slice_by}_{m}.csv"
        if not csv_path.exists():
            print(f"[warn] Missing slice csv (skipping): {csv_path}"); continue

        rows = read_slice_csv(csv_path)
        for r in rows:
            key = r["slice"]
            slices.setdefault(key, {})
            slices[key][m] = {
                "n": int(float(r["n"])),
                "f1_macro": float(r["f1_macro"]),
                "fpr": float(r["fpr"]),
                "fnr": float(r["fnr"]),
                "auc": (float(r["auc"]) if r.get("auc") not in (None, "", "nan") else None),
            }

    return slices


def best_model(metric_vals: Dict[str, Dict[str, Any]], metric: str, mode: str) -> Tuple[str, float]:
    """
    mode:
      - 'max' => worst (highest FPR/FNR)
      - 'min' => worst (lowest F1)
    """
    items = []
    for model, vals in metric_vals.items():
        if metric not in vals:
            continue
        items.append((model, vals[metric]))

    if not items:
        return ("", float("nan"))

    if mode == "max":
        return max(items, key=lambda x: x[1])
    if mode == "min":
        return min(items, key=lambda x: x[1])

    raise ValueError("mode must be max or min")


def write_leaderboard(run_dir: Path, slice_by: str, slices: Dict[str, Dict[str, Dict[str, Any]]], min_n: int) -> None:
    """
    Writes:
      - leaderboard_<slice_by>.csv
      - leaderboard_<slice_by>_top10_worst_fnr.csv
      - leaderboard_<slice_by>_top10_worst_fpr.csv
      - leaderboard_<slice_by>_top10_worst_f1.csv
    """
    rows = []
    for slice_val, per_model in slices.items():
        # Use min n across models to avoid weird comparisons
        n_min = min(per_model[m]["n"] for m in per_model if "n" in per_model[m])
        if n_min < min_n:
            continue

        worst_fnr_model, worst_fnr = best_model(per_model, "fnr", "max")
        worst_fpr_model, worst_fpr = best_model(per_model, "fpr", "max")
        worst_f1_model, worst_f1 = best_model(per_model, "f1_macro", "min")

        rows.append({
            "slice": slice_val,
            "n_min": n_min,
            "worst_fnr_model": worst_fnr_model,
            "worst_fnr": worst_fnr,
            "worst_fpr_model": worst_fpr_model,
            "worst_fpr": worst_fpr,
            "worst_f1_model": worst_f1_model,
            "worst_f1_macro": worst_f1,
        })

    out_all = run_dir / f"leaderboard_{slice_by}.csv"
    with out_all.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [
            "slice","n_min","worst_fnr_model","worst_fnr","worst_fpr_model","worst_fpr","worst_f1_model","worst_f1_macro"
        ])
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (-r["n_min"], r["slice"])))

    # Top-10 global worst slices by each metric
    def write_top10(metric: str, reverse: bool, fname: str):
        top = sorted(rows, key=lambda r: r[metric], reverse=reverse)[:10]
        out = run_dir / fname
        with out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(top[0].keys()) if top else list(rows[0].keys()))
            w.writeheader()
            w.writerows(top)

    if rows:
        write_top10("worst_fnr", True, f"leaderboard_{slice_by}_top10_worst_fnr.csv")
        write_top10("worst_fpr", True, f"leaderboard_{slice_by}_top10_worst_fpr.csv")
        write_top10("worst_f1_macro", False, f"leaderboard_{slice_by}_top10_worst_f1.csv")

    print(f"[ok] Wrote: {out_all}")
    if rows:
        print(f"[ok] Wrote: {run_dir / f'leaderboard_{slice_by}_top10_worst_fnr.csv'}")
        print(f"[ok] Wrote: {run_dir / f'leaderboard_{slice_by}_top10_worst_fpr.csv'}")
        print(f"[ok] Wrote: {run_dir / f'leaderboard_{slice_by}_top10_worst_f1.csv'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--slice_by", required=True, choices=["functionality", "target_ident"])
    ap.add_argument("--min_n", type=int, default=20)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    slices = load_all_slices(run_dir, args.slice_by)
    write_leaderboard(run_dir, args.slice_by, slices, min_n=args.min_n)


if __name__ == "__main__":
    main()

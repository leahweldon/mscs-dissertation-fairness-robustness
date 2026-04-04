"""
Plots per-group FPR and FNR gaps across the decision threshold sweep.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Dict

import csv
import matplotlib.pyplot as plt


def _find_csv(run_dir: Path, model_name: str) -> Path:
    candidates = sorted(run_dir.glob(f"fairness_threshold_sweep_{model_name}__*.csv"))
    if candidates:
        for pref in (f"fairness_threshold_sweep_{model_name}__p1_temp.csv", f"fairness_threshold_sweep_{model_name}__p1.csv"):
            p = run_dir / pref
            if p.exists():
                return p
        return candidates[0]

    legacy = run_dir / f"fairness_threshold_sweep_{model_name}.csv"
    if legacy.exists():
        return legacy

    raise FileNotFoundError(
        f"No fairness threshold sweep CSV found for model={model_name} in {run_dir}. "
        f"Expected fairness_threshold_sweep_{model_name}__*.csv or fairness_threshold_sweep_{model_name}.csv"
    )


def _read(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def plot(run_dir: Path, model_name: str) -> Path:
    csv_path = _find_csv(run_dir, model_name)
    rows = _read(csv_path)

    thr = [float(r["threshold"]) for r in rows]
    gap_fpr = [float(r.get("fpr_gap", "nan")) for r in rows]
    gap_fnr = [float(r.get("fnr_gap", "nan")) for r in rows]
    f1 = [float(r.get("f1_macro", "nan")) for r in rows]

    plt.figure(figsize=(8.5, 4.5))
    plt.plot(thr, f1, label="F1 (macro)")
    plt.plot(thr, gap_fpr, label="FPR gap")
    plt.plot(thr, gap_fnr, label="FNR gap")
    plt.xlabel("threshold")
    plt.ylabel("metric value")
    plt.title(f"Fairness threshold sweep: {model_name}\n({csv_path.name})")
    plt.legend()
    plt.grid(True, alpha=0.25)
    plt.tight_layout()

    out_png = run_dir / (csv_path.stem + ".png")
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[ok] Wrote: {out_png}")
    return out_png


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--model_name", required=True)
    args = ap.parse_args()

    plot(Path(args.run_dir), args.model_name)


if __name__ == "__main__":
    main()

"""
Threshold sweep plots showing F1, FPR, and FNR across decision thresholds for a model run.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Dict

import csv
import matplotlib.pyplot as plt


def _find_sweep_csv(run_dir: Path, model_name: str) -> Path:
    """
    Prefer the newer naming convention:
      threshold_sweep_<model>__<probcol>.csv
    Fallback to legacy:
      threshold_sweep_<model>.csv
    """
    # New convention candidates (most specific first)
    candidates = sorted(run_dir.glob(f"threshold_sweep_{model_name}__*.csv"))
    if candidates:
        # Prefer p1_temp if it exists, else p1, else first
        for pref in (f"threshold_sweep_{model_name}__p1_temp.csv", f"threshold_sweep_{model_name}__p1.csv"):
            p = run_dir / pref
            if p.exists():
                return p
        return candidates[0]

    legacy = run_dir / f"threshold_sweep_{model_name}.csv"
    if legacy.exists():
        return legacy

    raise FileNotFoundError(
        f"No threshold sweep CSV found for model={model_name} in {run_dir}. "
        f"Expected threshold_sweep_{model_name}__*.csv or threshold_sweep_{model_name}.csv"
    )


def read_sweep_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def plot_sweep(run_dir: Path, model_name: str) -> Path:
    csv_path = _find_sweep_csv(run_dir, model_name)
    rows = read_sweep_csv(csv_path)

    # Required columns
    thr = [float(r["threshold"]) for r in rows]
    f1 = [float(r["f1_macro"]) for r in rows]
    fpr = [float(r["fpr"]) for r in rows]
    fnr = [float(r["fnr"]) for r in rows]

    plt.figure(figsize=(8.5, 4.5))
    plt.plot(thr, f1, label="F1 (macro)")
    plt.plot(thr, fpr, label="FPR")
    plt.plot(thr, fnr, label="FNR")
    plt.xlabel("threshold")
    plt.ylabel("metric value")
    plt.title(f"Threshold sweep: {model_name}\n({csv_path.name})")
    plt.legend()
    plt.grid(True, alpha=0.25)
    plt.tight_layout()

    # Match naming to CSV basename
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

    plot_sweep(Path(args.run_dir), args.model_name)


if __name__ == "__main__":
    main()

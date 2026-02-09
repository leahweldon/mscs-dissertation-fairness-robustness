from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List, Dict

import matplotlib.pyplot as plt


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--model_name", required=True)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    csv_path = run_dir / f"fairness_threshold_sweep_{args.model_name}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing: {csv_path}")

    rows = read_csv(csv_path)

    thr = [float(r["threshold"]) for r in rows]
    worst_fpr = [float(r["worst_fpr"]) for r in rows]
    fpr_gap = [float(r["fpr_gap"]) for r in rows]
    worst_fnr = [float(r["worst_fnr"]) for r in rows]
    fnr_gap = [float(r["fnr_gap"]) for r in rows]

    plt.figure(figsize=(9, 5))
    plt.plot(thr, worst_fpr, label="Worst-group FPR")
    plt.plot(thr, fpr_gap, label="FPR gap (max-min)")
    plt.plot(thr, worst_fnr, label="Worst-group FNR")
    plt.plot(thr, fnr_gap, label="FNR gap (max-min)")
    plt.xlabel("Threshold")
    plt.ylabel("Rate")
    plt.ylim(0, 1)
    plt.title(f"Fairness vs threshold: {args.model_name} (slice=target_ident)")
    plt.legend()
    plt.tight_layout()

    out = run_dir / f"fairness_threshold_sweep_{args.model_name}.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[ok] Wrote: {out}")


if __name__ == "__main__":
    main()

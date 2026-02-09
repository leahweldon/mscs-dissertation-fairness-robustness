from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List, Dict

import matplotlib.pyplot as plt


def read_sweep_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def plot_sweep(run_dir: Path, model_name: str) -> None:
    csv_path = run_dir / f"threshold_sweep_{model_name}.csv"
    rows = read_sweep_csv(csv_path)

    thr = [float(r["threshold"]) for r in rows]
    f1 = [float(r["f1_macro"]) for r in rows]
    fpr = [float(r["fpr"]) for r in rows]
    fnr = [float(r["fnr"]) for r in rows]

    plt.figure(figsize=(8, 5))
    plt.plot(thr, f1, label="F1 (macro)")
    plt.plot(thr, fpr, label="FPR")
    plt.plot(thr, fnr, label="FNR")
    plt.xlabel("Threshold")
    plt.ylabel("Metric value")
    plt.ylim(0, 1)
    plt.title(f"Threshold sweep: {model_name}")
    plt.legend()
    plt.tight_layout()

    out = run_dir / f"threshold_sweep_{model_name}.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[ok] Wrote: {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--model_name", required=True)
    args = ap.parse_args()

    plot_sweep(Path(args.run_dir), args.model_name)


if __name__ == "__main__":
    main()

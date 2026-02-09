from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--model_name", required=True)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    jpath = run_dir / f"calibration_{args.model_name}.json"
    if not jpath.exists():
        raise FileNotFoundError(f"Missing calibration json: {jpath}")

    data = json.loads(jpath.read_text(encoding="utf-8"))
    bins = data["bins"]

    xs = []
    ys = []
    for b in bins:
        if b["count"] and b["mean_confidence"] is not None and b["accuracy"] is not None:
            xs.append(b["mean_confidence"])
            ys.append(b["accuracy"])

    plt.figure(figsize=(6, 6))
    plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    plt.plot(xs, ys, marker="o", label=args.model_name)
    plt.xlabel("Mean predicted confidence (p1)")
    plt.ylabel("Empirical accuracy (threshold=0.5)")
    plt.title(f"Reliability diagram: {args.model_name} (ECE={data['ece']:.3f})")
    plt.ylim(0, 1)
    plt.xlim(0, 1)
    plt.legend()
    plt.tight_layout()

    out = run_dir / f"calibration_{args.model_name}.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[ok] Wrote: {out}")


if __name__ == "__main__":
    main()

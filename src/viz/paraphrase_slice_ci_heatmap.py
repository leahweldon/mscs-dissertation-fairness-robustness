"""
Heatmap of per-slice paraphrase robustness CIs across datasets and backends.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def _pivot(df: pd.DataFrame, metric_col: str) -> pd.DataFrame:
    keep = df[["dataset", "backend", "slice_value", metric_col]].copy()
    keep["row"] = keep["dataset"].astype(str) + " | " + keep["slice_value"].astype(str)
    piv = keep.pivot_table(index="row", columns="backend", values=metric_col, aggfunc="mean")
    piv = piv.sort_index()
    piv = piv.reindex(sorted(piv.columns), axis=1)
    return piv


def _plot(piv: pd.DataFrame, title: str, out_png: Path) -> None:
    if piv.empty:
        out_png.write_text("empty\n", encoding="utf-8")
        return

    plt.figure(figsize=(1.6 * max(4, piv.shape[1]) + 4, 0.35 * max(8, piv.shape[0]) + 4))
    plt.imshow(piv.values, aspect="auto")
    plt.colorbar(label="CI width")
    plt.xticks(range(piv.shape[1]), list(piv.columns), rotation=25, ha="right")
    plt.yticks(range(piv.shape[0]), list(piv.index))
    plt.title(title)
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    piv_flip = _pivot(df, "flip_rate_ci_width")
    piv_mean = _pivot(df, "mean_abs_delta_ci_width")

    _plot(piv_flip, f"Paraphrase slice CI width (flip_rate) — {args.tag}", out_dir / f"{args.tag}_flip_ci_width.png")
    _plot(piv_mean, f"Paraphrase slice CI width (mean_abs_delta) — {args.tag}", out_dir / f"{args.tag}_meanabs_ci_width.png")

    print(f"[ok] Wrote: {out_dir / (args.tag + '_flip_ci_width.png')}")
    print(f"[ok] Wrote: {out_dir / (args.tag + '_meanabs_ci_width.png')}")


if __name__ == "__main__":
    main()

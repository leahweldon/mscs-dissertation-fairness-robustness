"""
Scatter plot of paraphrase API cost against robustness flip rate across runs.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def _pick_col(df: pd.DataFrame, candidates: list[str]) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"None of these columns exist: {candidates}. Found: {list(df.columns)}")


def _extract_exp_from_run_dir(run_dir: str) -> str:
    m = re.search(r"\b(exp\d+)\b", str(run_dir))
    return m.group(1) if m else ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robust_csv", required=True)
    ap.add_argument("--cost_csv", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--out_png", required=True)
    args = ap.parse_args()

    r = pd.read_csv(args.robust_csv)
    c = pd.read_csv(args.cost_csv)

    model_col_r = _pick_col(r, ["model", "model_name"])
    backend_col_r = _pick_col(r, ["backend"])
    dataset_col_r = _pick_col(r, ["dataset"])
    flip_col_r = _pick_col(r, ["flip_rate"])
    delta_col_r = _pick_col(r, ["mean_abs_delta"])
    run_dir_col_r = _pick_col(r, ["run_dir"])

    exp_col_c = _pick_col(c, ["experiment", "exp", "file"])
    cost_col_c = _pick_col(c, ["cost_usd", "estimated_cost_usd", "cost"])

    rr = r.copy()
    rr["exp"] = rr[run_dir_col_r].map(_extract_exp_from_run_dir)

    cc = c.copy()
    if exp_col_c == "file":
        cc["exp"] = cc["file"].astype(str).str.replace("_cost.md", "", regex=False).str.replace("_cost.csv", "", regex=False)
    else:
        cc["exp"] = cc[exp_col_c].astype(str)

    m = rr.merge(cc[["exp", cost_col_c]].rename(columns={cost_col_c: "cost_usd"}), on="exp", how="left")
    m["label"] = m[dataset_col_r].astype(str) + " | " + m[backend_col_r].astype(str)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    m.to_csv(out_csv, index=False)

    out_png = Path(args.out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(9, 5))
    for model in sorted(m[model_col_r].unique()):
        sub = m[m[model_col_r] == model].copy()
        plt.scatter(sub["cost_usd"], sub[flip_col_r], label=model)

    plt.xlabel("Estimated cost (USD)")
    plt.ylabel("Flip rate")
    plt.title("LLM paraphrase robustness vs cost (v2)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()

    out_csv2 = out_csv.with_name(out_csv.stem + "_meanabsdelta" + out_csv.suffix)
    out_png2 = out_png.with_name(out_png.stem + "_meanabsdelta" + out_png.suffix)

    plt.figure(figsize=(9, 5))
    for model in sorted(m[model_col_r].unique()):
        sub = m[m[model_col_r] == model].copy()
        plt.scatter(sub["cost_usd"], sub[delta_col_r], label=model)

    plt.xlabel("Estimated cost (USD)")
    plt.ylabel("Mean |Δp(toxic)|")
    plt.title("LLM paraphrase mean |Δ| vs cost (v2)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png2, dpi=200)
    plt.close()

    m.to_csv(out_csv2, index=False)

    print(f"[ok] wrote {out_csv}")
    print(f"[ok] wrote {out_png}")
    print(f"[ok] wrote {out_csv2}")
    print(f"[ok] wrote {out_png2}")


if __name__ == "__main__":
    main()

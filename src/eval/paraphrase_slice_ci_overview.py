"""
Cross-dataset CI overview of paraphrase robustness metrics, broken down by backend and model.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import yaml


def _read_yaml(path: Path) -> Dict:
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


def _detect_backend(cfg: Dict) -> str:
    r = cfg.get("robustness") or {}
    if not (r.get("enabled") and r.get("type") == "paraphrase"):
        return "none"
    return str(r.get("backend") or "unknown")


def _detect_dataset(cfg: Dict) -> str:
    d = cfg.get("dataset") or {}
    t = str(d.get("type") or "unknown")
    if "hf_id" in d:
        return f"{t}:{d.get('hf_id')}"
    if "path" in d:
        return f"{t}:{d.get('path')}"
    return t


def _detect_expname(cfg: Dict, run_dir: Path) -> str:
    x = cfg.get("experiment_name")
    if x:
        return str(x)
    return run_dir.name


def _load_ci_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _md_table(df: pd.DataFrame, cols: List[str]) -> str:
    show = df[cols].copy()
    return show.to_markdown(index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dirs", nargs="+", required=True)
    ap.add_argument("--slice_by", required=True, choices=["target_ident", "functionality", "group_mention"])
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--out_md", required=True)
    args = ap.parse_args()

    rows: List[Dict] = []

    for rd in [Path(x) for x in args.run_dirs]:
        cfg_path = rd / "config_used.yaml"
        cfg = _read_yaml(cfg_path) if cfg_path.exists() else {}

        backend = _detect_backend(cfg)
        dataset = _detect_dataset(cfg)
        expname = _detect_expname(cfg, rd)

        ci_path = rd / f"paraphrase_slice_{args.slice_by}_{args.model_name}_ci.csv"
        if not ci_path.exists():
            print(f"[warn] missing: {ci_path}")
            continue

        df = _load_ci_csv(ci_path)
        if df.empty:
            continue

        for r in df.to_dict(orient="records"):
            r2 = dict(r)
            r2["run_dir"] = str(rd)
            r2["experiment"] = expname
            r2["backend"] = backend
            r2["dataset"] = dataset
            r2["model"] = args.model_name
            r2["slice_by"] = args.slice_by

            r2["mean_abs_delta_ci_width"] = float(r2["mean_abs_delta_ci_high"]) - float(r2["mean_abs_delta_ci_low"])
            r2["flip_rate_ci_width"] = float(r2["flip_rate_ci_high"]) - float(r2["flip_rate_ci_low"])
            rows.append(r2)

    out_csv = Path(args.out_csv)
    out_md = Path(args.out_md)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        out_csv.write_text("empty\n", encoding="utf-8")
        out_md.write_text("# CI overview\n\nNo CI files found.\n", encoding="utf-8")
        print(f"[ok] Wrote empty: {out_csv}")
        print(f"[ok] Wrote empty: {out_md}")
        return

    out_df = pd.DataFrame(rows)

    key_cols = [
        "dataset", "backend", "slice_value", "n_pairs",
        "mean_abs_delta", "mean_abs_delta_ci_low", "mean_abs_delta_ci_high", "mean_abs_delta_ci_width",
        "delta_pvalue", "delta_cohens_d",
        "flip_rate", "flip_rate_ci_low", "flip_rate_ci_high", "flip_rate_ci_width",
        "flip_pvalue", "flip_cohens_d",
        "run_dir",
    ]
    for c in key_cols:
        if c not in out_df.columns:
            out_df[c] = ""

    out_df = out_df[key_cols].sort_values(["dataset", "backend", "slice_value"], ascending=[True, True, True])
    out_df.to_csv(out_csv, index=False)

    # sort by flip_rate for the md preview so the most interesting slices show first
    show_df = out_df.copy()
    if "flip_rate" in show_df.columns:
        show_df = show_df.sort_values("flip_rate", ascending=False)

    md = []
    md.append("# Paraphrase slice CI overview")
    md.append("")
    md.append(f"- slice_by: `{args.slice_by}`")
    md.append(f"- model: `{args.model_name}`")
    md.append("")
    md.append("Top 40 rows sorted by flip_rate descending (most affected slices first):")
    md.append("")
    display_cols = [
        "dataset", "backend", "slice_value", "n_pairs",
        "mean_abs_delta", "mean_abs_delta_ci_width", "delta_pvalue",
        "flip_rate", "flip_rate_ci_width", "flip_pvalue", "flip_cohens_d",
    ]
    md.append(_md_table(show_df.head(40), [c for c in display_cols if c in show_df.columns]))
    md.append("")
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"[ok] Wrote: {out_csv}")
    print(f"[ok] Wrote: {out_md}")


if __name__ == "__main__":
    main()

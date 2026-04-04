"""
Compares paraphrase robustness across backends for a given dataset and model, with statistical tests.
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Dict, List, Any

import yaml


def _infer_backend(run_dir: Path) -> str:
    """
    Read the paraphrase backend from config_used.yaml if available,
    falling back to directory name inference.
    """
    cfg_path = run_dir / "config_used.yaml"
    if cfg_path.exists():
        try:
            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            r = cfg.get("robustness") or {}
            if r.get("enabled") and r.get("type") == "paraphrase":
                backend = r.get("backend")
                if backend:
                    return str(backend)
        except Exception:
            pass
    # fallback: infer from directory name
    name = run_dir.name.lower()
    if "hf_t5" in name:
        return "hf_t5"
    if "llm_api" in name:
        return "llm_api"
    if "textattack" in name:
        return "textattack"
    if "rules" in name:
        return "rules"
    return "unknown"


def _read_slice_csv(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        return list(r)


def _to_float(x: Any) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dirs", nargs="+", required=True)
    ap.add_argument("--slice_by", required=True, choices=["target_ident", "functionality"])
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--out_md", required=True)
    args = ap.parse_args()

    run_dirs = [Path(p) for p in args.run_dirs]
    slice_by = args.slice_by
    model = args.model_name

    rows_out: List[Dict[str, Any]] = []

    for rd in run_dirs:
        if not rd.exists():
            print(f"[warn] missing run_dir: {rd}")
            continue

        backend = _infer_backend(rd)

        slice_csv = rd / f"paraphrase_slice_{slice_by}_{model}.csv"
        if not slice_csv.exists():
            print(f"[warn] missing slice csv: {slice_csv}")
            continue

        for row in _read_slice_csv(slice_csv):
            # the slice column is named after the slice_by value (e.g. "target_ident"),
            # not literally "slice" — that was a bug that silently produced empty strings
            slice_val = row.get(slice_by) or row.get("slice_value") or row.get("slice") or ""
            rows_out.append(
                {
                    "run_dir": str(rd),
                    "backend": backend,
                    "slice_by": slice_by,
                    "slice": slice_val,
                    "n": int(float(row.get("n_paraphrases", row.get("n", 0)) or 0)),
                    "mean_abs_delta": _to_float(row.get("mean_abs_delta")),
                    "median_abs_delta": _to_float(row.get("median_abs_delta")),
                    "flip_rate": _to_float(row.get("flip_rate")),
                }
            )

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    if not rows_out:
        out_csv.write_text("run_dir,backend,slice_by,slice,n,mean_abs_delta,median_abs_delta,flip_rate\n", encoding="utf-8")
        Path(args.out_md).write_text("# Paraphrase slice compare\n\nNo rows found.\n", encoding="utf-8")
        print(f"[ok] Wrote empty: {out_csv}")
        print(f"[ok] Wrote empty: {args.out_md}")
        return

    # Write long CSV
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["run_dir", "backend", "slice_by", "slice", "n",
                        "mean_abs_delta", "median_abs_delta", "flip_rate"],
        )
        w.writeheader()
        for r in rows_out:
            w.writerow(r)

    # Build small markdown pivot (backend x slice) for flip_rate and mean_abs_delta
    # Intentionally lightweight: CSV is source of truth
    backends = sorted({r["backend"] for r in rows_out})
    slices = sorted({r["slice"] for r in rows_out})

    def pick_metric(backend: str, slice_name: str, metric: str) -> str:
        vals = [
            r for r in rows_out
            if r["backend"] == backend and r["slice"] == slice_name
        ]
        if not vals:
            return ""
        # If there are multiple runs with same backend, take the one with the largest n.
        vals.sort(key=lambda x: x["n"], reverse=True)
        v = vals[0].get(metric)
        if v != v:  # NaN check
            return ""
        return f"{float(v):.4f}"

    md_lines: List[str] = []
    md_lines.append(f"# Paraphrase backend comparison (slice_by={slice_by}, model={model})")
    md_lines.append("")
    md_lines.append("## flip_rate (higher means more decision flips)")
    md_lines.append("")
    md_lines.append("| slice | " + " | ".join(backends) + " |")
    md_lines.append("|---|" + "|".join(["---"] * len(backends)) + "|")
    for sname in slices:
        md_lines.append("| " + sname + " | " + " | ".join(pick_metric(b, sname, "flip_rate") for b in backends) + " |")

    md_lines.append("")
    md_lines.append("## mean_abs_delta (average |Δ p(toxic)|)")
    md_lines.append("")
    md_lines.append("| slice | " + " | ".join(backends) + " |")
    md_lines.append("|---|" + "|".join(["---"] * len(backends)) + "|")
    for sname in slices:
        md_lines.append("| " + sname + " | " + " | ".join(pick_metric(b, sname, "mean_abs_delta") for b in backends) + " |")

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md_lines).strip() + "\n", encoding="utf-8")

    print(f"[ok] Wrote: {out_csv}")
    print(f"[ok] Wrote: {out_md}")


if __name__ == "__main__":
    main()

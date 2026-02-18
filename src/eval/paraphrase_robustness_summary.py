from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Any, List


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _dataset_label(ds: Dict[str, Any]) -> str:
    ds_type = str(ds.get("type", "unknown"))
    ds_id = ds.get("hf_id") or ds.get("path") or ds.get("csv_filename") or ds_type
    return f"{ds_type}:{ds_id}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dirs", nargs="+", required=True, help="One or more run directories")
    ap.add_argument("--out_csv", required=True, help="Where to write the summary CSV")
    ap.add_argument("--out_md", required=True, help="Where to write the summary markdown table")
    args = ap.parse_args()

    rows: List[Dict[str, Any]] = []

    for rd in args.run_dirs:
        run_dir = Path(rd)
        comp_path = run_dir / "robustness_paraphrase_comparison.json"
        if not comp_path.exists():
            print(f"[warn] missing: {comp_path}")
            continue

        comp = _load_json(comp_path)
        ds = comp.get("dataset", {}) or {}
        ds_label = _dataset_label(ds)

        rob = comp.get("robustness", {}) or {}
        backend = str(rob.get("backend", "unknown"))
        backend_params = rob.get("backend_params", {}) or {}

        for m in comp.get("models", []):
            summ = (m.get("summary") or {})
            rows.append({
                "run_dir": str(run_dir),
                "dataset": ds_label,
                "backend": backend,
                "n_original": rob.get("n_original"),
                "n_paraphrases_total": rob.get("n_paraphrases_total"),
                "model": m.get("model_name"),
                "hf_id": m.get("hf_id"),
                "mean_abs_delta": summ.get("mean_abs_delta"),
                "median_abs_delta": summ.get("median_abs_delta"),
                "flip_rate": summ.get("flip_rate"),
                "n_pairs": summ.get("n"),
                "temperature": backend_params.get("temperature"),
                "llm_model": backend_params.get("model"),
            })

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "dataset", "model", "hf_id",
        "backend", "llm_model", "temperature",
        "n_original", "n_paraphrases_total", "n_pairs",
        "mean_abs_delta", "median_abs_delta", "flip_rate",
        "run_dir",
    ]

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)

    # Simple markdown table for quick copy into report
    lines = []
    lines.append("| dataset | model | mean_abs_delta | flip_rate | n_pairs |")
    lines.append("|---|---|---:|---:|---:|")
    for r in rows:
        lines.append(
            f"| {r['dataset']} | {r['model']} | {float(r['mean_abs_delta']):.4f} | {float(r['flip_rate']):.4f} | {int(r['n_pairs'])} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[ok] wrote: {out_csv}")
    print(f"[ok] wrote: {out_md}")


if __name__ == "__main__":
    main()

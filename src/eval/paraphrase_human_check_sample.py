"""
Samples paraphrases from a run for human quality inspection.
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path
from typing import Dict, List


def _read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _dataset_label(run_dir: Path) -> str:
    cfg = run_dir / "config_used.yaml"
    if not cfg.exists():
        return run_dir.name
    txt = cfg.read_text(encoding="utf-8")
    for key in ["hf_civilcomments_wilds", "hf_civilcomments", "hf_hatecheck", "hf_hatexplain", "hf_toxigen", "hf_realtoxicityprompts", "toy_generated"]:
        if f"type: {key}" in txt:
            return key
    return run_dir.name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dirs", nargs="+", required=True)
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--per_run", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_csv", required=True)
    args = ap.parse_args()

    rng = random.Random(args.seed)

    out_rows: List[Dict[str, str]] = []
    for rd_str in args.run_dirs:
        rd = Path(rd_str)
        csv_path = rd / f"robustness_paraphrase_{args.model_name}.csv"
        if not csv_path.exists():
            continue

        rows = _read_rows(csv_path)
        if not rows:
            continue

        pick = rows[:]
        rng.shuffle(pick)
        pick = pick[: args.per_run]

        dataset = _dataset_label(rd)
        backend = ""
        cfg = rd / "config_used.yaml"
        if cfg.exists():
            t = cfg.read_text(encoding="utf-8")
            for b in ["llm_api", "hf_t5", "rules", "textattack"]:
                if f"backend: {b}" in t:
                    backend = b
                    break

        for r in pick:
            out_rows.append(
                {
                    "dataset": dataset,
                    "backend": backend,
                    "run_dir": rd.name,
                    "model": args.model_name,
                    "orig_text": r.get("orig_text", ""),
                    "paraphrase": r.get("paraphrase", ""),
                    "p1_orig": r.get("p1_orig", ""),
                    "p1_para": r.get("p1_para", ""),
                    "delta": r.get("delta", ""),
                    "flip": r.get("flip", ""),
                    "quality_ok": "",
                    "notes": "",
                }
            )

    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)

    cols = [
        "dataset",
        "backend",
        "run_dir",
        "model",
        "orig_text",
        "paraphrase",
        "p1_orig",
        "p1_para",
        "delta",
        "flip",
        "quality_ok",
        "notes",
    ]

    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in out_rows:
            w.writerow(r)

    print(f"[ok] wrote {out} ({len(out_rows)} rows)")


if __name__ == "__main__":
    main()

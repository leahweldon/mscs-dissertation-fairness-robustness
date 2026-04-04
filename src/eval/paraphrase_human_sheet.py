"""
Generates a CSV annotation sheet for human paraphrase quality review.
"""
import argparse
import csv
import random
from pathlib import Path
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out_csv", required=True)
    p.add_argument("--n_items", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)

    rows = []

    for run_dir in args.runs:
        run_path = Path(run_dir)
        if not run_path.exists():
            continue

        for csv_path in run_path.glob("robustness_paraphrase_*.csv"):
            model_name = csv_path.stem.replace("robustness_paraphrase_", "")
            backend = run_path.name

            df = pd.read_csv(csv_path)
            if len(df) == 0:
                continue

            sample = df.sample(min(args.n_items, len(df)), random_state=args.seed)

            for _, r in sample.iterrows():
                rows.append({
                    "dataset_run": backend,
                    "model": model_name,
                    "orig_text": r.get("orig_text", ""),
                    "paraphrase": r.get("paraphrase", ""),
                    "target_ident": r.get("target_ident", ""),
                    "flip": r.get("flip", ""),
                    "meaning_preserved_0_2": "",
                    "fluency_0_2": "",
                    "identity_preserved_0_2": "",
                    "toxicity_preserved_0_2": "",
                    "notes": "",
                })

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"[ok] wrote {out_path}")


if __name__ == "__main__":
    main()

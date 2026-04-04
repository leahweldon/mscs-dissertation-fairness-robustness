"""
Aggregates human paraphrase quality annotation scores across datasets and backends.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
import pandas as pd


def infer_backend(dataset_run: str) -> str:
    s = (dataset_run or "").lower()
    if "textattack" in s:
        return "textattack"
    if "hf_t5" in s or "t5" in s:
        return "hf_t5"
    if "rules" in s:
        return "rules"
    if "llm_api" in s:
        return "llm_api"
    return "unknown"


def load_one(csv_path: Path, dataset_name: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["dataset"] = dataset_name
    df["backend"] = df["dataset_run"].astype(str).map(infer_backend)
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    metrics = {
        "n": ("final_ok_0_1", "size"),
        "ok_rate": ("final_ok_0_1", "mean"),
        "meaning_mean": ("meaning_preserved_0_2", "mean"),
        "fluency_mean": ("fluency_0_2", "mean"),
        "identity_mean": ("identity_preserved_0_2", "mean"),
        "toxicity_mean": ("toxicity_preserved_0_2", "mean"),
    }
    out = df.groupby(["dataset", "backend"], as_index=False).agg(**metrics)
    return out.sort_values(["dataset", "backend"]).reset_index(drop=True)


def summarize_backend_model(df: pd.DataFrame) -> pd.DataFrame:
    metrics = {
        "n": ("final_ok_0_1", "size"),
        "ok_rate": ("final_ok_0_1", "mean"),
        "meaning_mean": ("meaning_preserved_0_2", "mean"),
        "fluency_mean": ("fluency_0_2", "mean"),
        "identity_mean": ("identity_preserved_0_2", "mean"),
        "toxicity_mean": ("toxicity_preserved_0_2", "mean"),
    }
    out = df.groupby(["dataset", "backend", "model"], as_index=False).agg(**metrics)
    return out.sort_values(["dataset", "backend", "model"]).reset_index(drop=True)


def df_to_md_table(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--civil_csv", required=True)
    ap.add_argument("--hatecheck_csv", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--out_md", required=True)
    ap.add_argument("--out_backend_model_csv", required=True)
    ap.add_argument("--out_backend_model_md", required=True)
    args = ap.parse_args()

    civil = load_one(Path(args.civil_csv), "civilcomments")
    hate = load_one(Path(args.hatecheck_csv), "hatecheck")
    df = pd.concat([civil, hate], ignore_index=True)

    out1 = summarize(df)
    out2 = summarize_backend_model(df)

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out1.to_csv(args.out_csv, index=False)
    out2.to_csv(args.out_backend_model_csv, index=False)

    md1 = []
    md1.append("# Paraphrase human quality cross-dataset summary\n")
    md1.append("## By dataset and backend\n")
    md1.append(df_to_md_table(out1) + "\n")
    md1.append("\n## By dataset, backend, and model\n")
    md1.append(df_to_md_table(out2) + "\n")

    Path(args.out_md).write_text("\n".join(md1), encoding="utf-8")
    Path(args.out_backend_model_md).write_text("\n".join(md1), encoding="utf-8")


if __name__ == "__main__":
    main()

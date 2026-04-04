"""
Summarises human paraphrase quality annotations for a single dataset run.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import pandas as pd


def _backend_from_run(run: str) -> str:
    s = (run or "").lower()
    if "textattack" in s:
        return "textattack"
    if "hf_t5" in s or "t5" in s:
        return "hf_t5"
    if "rules" in s:
        return "rules"
    if "llm_api" in s or "openai" in s:
        return "llm_api"
    return "unknown"


def _to_float(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _safe_mean(x: pd.Series) -> float:
    x = _to_float(x).dropna()
    return float(x.mean()) if len(x) else float("nan")


def _safe_rate_ok(x: pd.Series) -> float:
    x = _to_float(x).dropna()
    return float((x >= 0.5).mean()) if len(x) else float("nan")


def summarize(in_csv: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(in_csv)

    required = [
        "dataset_run",
        "model",
        "meaning_preserved_0_2",
        "fluency_0_2",
        "identity_preserved_0_2",
        "toxicity_preserved_0_2",
        "final_ok_0_1",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns in input CSV: {missing}")

    df["backend"] = df["dataset_run"].astype(str).map(_backend_from_run)

    score_cols = [
        "meaning_preserved_0_2",
        "fluency_0_2",
        "identity_preserved_0_2",
        "toxicity_preserved_0_2",
        "final_ok_0_1",
    ]
    for c in score_cols:
        df[c] = _to_float(df[c])

    by_backend_model = (
        df.groupby(["backend", "model"], dropna=False)
        .agg(
            n=("final_ok_0_1", "count"),
            ok_rate=("final_ok_0_1", _safe_rate_ok),
            meaning_mean=("meaning_preserved_0_2", _safe_mean),
            fluency_mean=("fluency_0_2", _safe_mean),
            identity_mean=("identity_preserved_0_2", _safe_mean),
            toxicity_mean=("toxicity_preserved_0_2", _safe_mean),
        )
        .reset_index()
        .sort_values(["backend", "model"])
    )

    by_backend = (
        df.groupby(["backend"], dropna=False)
        .agg(
            n=("final_ok_0_1", "count"),
            ok_rate=("final_ok_0_1", _safe_rate_ok),
            meaning_mean=("meaning_preserved_0_2", _safe_mean),
            fluency_mean=("fluency_0_2", _safe_mean),
            identity_mean=("identity_preserved_0_2", _safe_mean),
            toxicity_mean=("toxicity_preserved_0_2", _safe_mean),
        )
        .reset_index()
        .sort_values(["backend"])
    )

    overall = pd.DataFrame(
        [
            {
                "backend": "ALL",
                "n": int(df["final_ok_0_1"].count()),
                "ok_rate": _safe_rate_ok(df["final_ok_0_1"]),
                "meaning_mean": _safe_mean(df["meaning_preserved_0_2"]),
                "fluency_mean": _safe_mean(df["fluency_0_2"]),
                "identity_mean": _safe_mean(df["identity_preserved_0_2"]),
                "toxicity_mean": _safe_mean(df["toxicity_preserved_0_2"]),
            }
        ]
    )

    return by_backend_model, by_backend, overall


def _fmt(x: Optional[float], ndp: int = 3) -> str:
    if x is None:
        return ""
    try:
        if pd.isna(x):
            return ""
    except Exception:
        pass
    return f"{float(x):.{ndp}f}"


def write_md(out_md: Path, by_backend_model: pd.DataFrame, by_backend: pd.DataFrame, overall: pd.DataFrame) -> None:
    def md_table(df: pd.DataFrame, cols: list[str]) -> str:
        d = df.copy()
        for c in d.columns:
            if c in ("n",):
                continue
            if c.endswith("_mean") or c == "ok_rate":
                d[c] = d[c].map(lambda v: _fmt(v, 3))
        return d[cols].to_markdown(index=False)

    lines = []
    lines.append("# Paraphrase human quality summary (CivilComments)\n")

    lines.append("## Overall\n")
    lines.append(md_table(overall, ["backend", "n", "ok_rate", "meaning_mean", "fluency_mean", "identity_mean", "toxicity_mean"]))
    lines.append("\n")

    lines.append("## By backend\n")
    lines.append(md_table(by_backend, ["backend", "n", "ok_rate", "meaning_mean", "fluency_mean", "identity_mean", "toxicity_mean"]))
    lines.append("\n")

    lines.append("## By backend and model\n")
    lines.append(md_table(by_backend_model, ["backend", "model", "n", "ok_rate", "meaning_mean", "fluency_mean", "identity_mean", "toxicity_mean"]))
    lines.append("\n")

    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--out_md", required=True)
    args = ap.parse_args()

    in_csv = Path(args.in_csv)
    out_csv = Path(args.out_csv)
    out_md = Path(args.out_md)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)

    by_backend_model, by_backend, overall = summarize(in_csv)

    out_long = out_csv
    by_backend_model.to_csv(out_long, index=False)
    write_md(out_md, by_backend_model, by_backend, overall)

    print(f"[ok] Wrote: {out_long}")
    print(f"[ok] Wrote: {out_md}")


if __name__ == "__main__":
    main()

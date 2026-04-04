"""
Correlates per-instance human quality ratings with model robustness flip rates.
"""
import argparse
import re
from pathlib import Path

import pandas as pd
from scipy import stats as scipy_stats


def _run_dir_from_dataset_run(runs_root: Path, dataset_run: str) -> Path:
    s = str(dataset_run).strip()
    if not s:
        return Path("")
    if s.startswith("results/runs/"):
        return Path(s)
    return runs_root / s


def _robust_csv_for_run(run_dir: Path, model: str) -> Path:
    return run_dir / f"robustness_paraphrase_{model}.csv"


def _pick(df: pd.DataFrame, candidates: list[str]) -> str:
    cols = {c.strip().lower(): c for c in df.columns}
    for k in candidates:
        if k.lower() in cols:
            return cols[k.lower()]
    raise KeyError(f"Missing one of {candidates}. Found={list(df.columns)}")


def _norm_text(x: str) -> str:
    x = "" if x is None else str(x)
    x = (
        x.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("&quot;", '"')
        .replace("&#8220;", '"')
        .replace("&#8221;", '"')
        .replace("&apos;", "'")
        .replace("&#39;", "'")
        .replace("&amp;", "&")
    )
    x = re.sub(r"\s+", " ", x).strip()
    return x


def _norm_key(a: str, b: str) -> str:
    return _norm_text(a) + "\n---\n" + _norm_text(b)


def _infer_dataset_from_human_filename(p: Path) -> str:
    name = p.name.lower()
    name = name.replace("paraphrase_human_check_", "")
    name = name.replace("_final.csv", "")
    return name


def _infer_backend_from_run_dir(run_dir: str) -> str:
    s = str(run_dir).lower()
    if "textattack" in s:
        return "textattack"
    if "rules" in s:
        return "rules"
    if "hf_t5" in s or "t5" in s:
        return "hf_t5"
    if "llm_api" in s:
        return "llm_api"
    return ""


def _load_robust_csv(p: Path) -> pd.DataFrame:
    # Use python engine to handle embedded newlines/commas in text fields
    df = pd.read_csv(p, engine="python", on_bad_lines="skip")
    df.columns = [c.strip() for c in df.columns]

    ocol = _pick(df, ["orig_text", "original", "text", "text_orig", "source_text"])
    pcol = _pick(df, ["paraphrase", "paraphrased", "text_para", "paraphrase_text", "target_text"])
    # 'delta' is the column name in robustness CSVs (abs value taken below)
    dcol = _pick(df, ["abs_delta", "mean_abs_delta", "delta_abs", "absdiff", "abs_diff", "abs_change", "delta"])
    fcol = _pick(df, ["flip", "flipped", "is_flip", "changed_label", "label_flip"])

    out = df[[ocol, pcol, dcol, fcol]].copy()
    out.rename(
        columns={ocol: "orig_text", pcol: "paraphrase", dcol: "abs_delta", fcol: "model_flip"},
        inplace=True,
    )

    out["pair_key"] = out.apply(lambda r: _norm_key(r["orig_text"], r["paraphrase"]), axis=1)
    out["model_flip"] = out["model_flip"].astype(int)
    out["abs_delta"] = out["abs_delta"].astype(float).abs()

    out = out.drop_duplicates(subset=["pair_key"], keep="first")
    return out[["pair_key", "model_flip", "abs_delta"]]


def _load_one_human(p: Path) -> pd.DataFrame:
    df = pd.read_csv(p)
    df.columns = [c.strip() for c in df.columns]

    ocol = _pick(df, ["orig_text"])
    pcol = _pick(df, ["paraphrase"])
    mcol = _pick(df, ["model"])

    if "dataset_run" not in df.columns:
        raise KeyError(f"{p}: missing required column 'dataset_run'")

    dataset = _infer_dataset_from_human_filename(p)

    cols = [
        "dataset_run",
        ocol,
        pcol,
        mcol,
        "meaning_preserved_0_2",
        "fluency_0_2",
        "identity_preserved_0_2",
        "toxicity_preserved_0_2",
        "final_ok_0_1",
        "reason",
    ]

    if "notes" in df.columns:
        cols.append("notes")
    if "backend" in df.columns:
        cols.append("backend")

    out = df[cols].copy()
    out.rename(columns={ocol: "orig_text", pcol: "paraphrase", mcol: "model"}, inplace=True)

    if "backend" not in out.columns:
        out["backend"] = ""

    out["backend"] = out["backend"].astype(str).str.strip().str.lower()

    mask = out["backend"].isin(["", "nan", "none"])
    out.loc[mask, "backend"] = out.loc[mask, "dataset_run"].astype(str).apply(_infer_backend_from_run_dir)

    out["dataset"] = dataset
    out["pair_key"] = out.apply(lambda r: _norm_key(r["orig_text"], r["paraphrase"]), axis=1)
    out["model"] = out["model"].astype(str).str.strip()
    out["backend"] = out["backend"].astype(str).str.strip().str.lower()

    return out


def _load_all_humans(human_dir: Path, human_glob: str) -> pd.DataFrame:
    paths = sorted(human_dir.glob(human_glob))
    if not paths:
        raise SystemExit(f"No human CSVs found in {human_dir} matching {human_glob}")
    return pd.concat([_load_one_human(p) for p in paths], ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--human_dir", default="docs/analysis")
    ap.add_argument("--human_glob", default="paraphrase_human_check_*_final.csv")
    ap.add_argument("--runs_root", default="results/runs")
    ap.add_argument("--out_csv", default="docs/analysis/paraphrase_human_instance_vs_robustness.csv")
    ap.add_argument("--out_md", default="docs/analysis/paraphrase_human_instance_vs_robustness.md")
    args = ap.parse_args()

    human_dir = Path(args.human_dir)
    runs_root = Path(args.runs_root)

    human = _load_all_humans(human_dir, args.human_glob)

    robust_cache: dict[str, pd.DataFrame | None] = {}
    all_rows = []
    missing = []

    for _, row in human.iterrows():
        dataset_run = row["dataset_run"]
        model = row["model"]

        run_dir = _run_dir_from_dataset_run(runs_root, dataset_run)
        robust_path = _robust_csv_for_run(run_dir, model)

        cache_key = str(robust_path)

        if cache_key not in robust_cache:
            if robust_path.exists():
                robust_cache[cache_key] = _load_robust_csv(robust_path)
            else:
                robust_cache[cache_key] = None

        robust = robust_cache[cache_key]

        one = row.to_frame().T.copy()

        if robust is None:
            one["model_flip"] = pd.NA
            one["abs_delta"] = pd.NA
            one["matched"] = 0
            missing.append((str(dataset_run), str(model)))
        else:
            merged_one = one.merge(robust, on="pair_key", how="left")
            merged_one["matched"] = (~merged_one["model_flip"].isna()).astype(int)
            one = merged_one

        all_rows.append(one)

    if not all_rows:
        raise SystemExit(f"No merges produced rows. Missing runs/models: {missing}")

    merged = pd.concat(all_rows, ignore_index=True)
    merged["model_flip"] = merged["model_flip"].fillna(-1).astype(int)
    merged["abs_delta"] = merged["abs_delta"].fillna(-1.0).astype(float)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_csv, index=False)

    m_ok = merged[merged["matched"] == 1].copy()

    lines = []
    lines.append("# Human annotation vs robustness (instance-level)\n")
    lines.append(f"- Human glob: `{args.human_glob}`\n")
    lines.append(f"- Runs root: `{args.runs_root}`\n")
    lines.append(f"- Total human rows: {len(merged)}\n")
    lines.append(f"- Matched to robustness: {int(m_ok['matched'].sum())} / {len(merged)}\n\n")

    if len(m_ok) > 0:
        by = m_ok.groupby(["dataset", "backend", "model"], as_index=False).agg(
            n=("pair_key", "size"),
            model_flip_rate=("model_flip", "mean"),
            abs_delta_mean=("abs_delta", "mean"),
            ok_rate=("final_ok_0_1", "mean"),
            meaning_mean=("meaning_preserved_0_2", "mean"),
            fluency_mean=("fluency_0_2", "mean"),
            identity_mean=("identity_preserved_0_2", "mean"),
            toxicity_mean=("toxicity_preserved_0_2", "mean"),
        )

        lines.append("## By dataset / backend / model\n\n")
        lines.append(by.to_markdown(index=False))
        lines.append("\n")

        # Spearman correlations: quality ratings are ordinal (0/1/2), so Spearman is appropriate.
        quality_cols = [
            ("final_ok_0_1",          "ok"),
            ("meaning_preserved_0_2", "meaning"),
            ("fluency_0_2",           "fluency"),
            ("identity_preserved_0_2","identity"),
            ("toxicity_preserved_0_2","toxicity"),
        ]
        robustness_cols = [
            ("model_flip", "flip"),
            ("abs_delta",  "abs_delta"),
        ]

        lines.append("\n## Correlation: human quality vs model behavior\n")
        lines.append("Spearman rho (p-value). Negative rho for flip means quality=good → model stable.\n")
        lines.append("| quality | vs | rho | p |")
        lines.append("|---|---|---:|---:|")

        for qcol, qname in quality_cols:
            if qcol not in m_ok.columns:
                continue
            q = m_ok[qcol].astype(float)
            for rcol, rname in robustness_cols:
                if rcol not in m_ok.columns:
                    continue
                r_vals = m_ok[rcol].astype(float)
                mask = q.notna() & r_vals.notna() & (q.nunique() > 1) & (r_vals.nunique() > 1)
                if mask.sum() < 10:
                    continue
                rho, pval = scipy_stats.spearmanr(q[mask], r_vals[mask])
                lines.append(f"| {qname} | {rname} | {rho:.4f} | {pval:.4f} |")

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")

    print(f"[ok] wrote {out_csv}")
    print(f"[ok] wrote {out_md}")

    if missing:
        missing_unique = sorted(set(missing))
        print(f"[warn] missing robustness csv for {len(missing_unique)} run/model combinations:")
        for item in missing_unique[:20]:
            print("   ", item)
        if len(missing_unique) > 20:
            print(f"   ... and {len(missing_unique) - 20} more")


if __name__ == "__main__":
    main()
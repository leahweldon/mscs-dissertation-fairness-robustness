"""
Aggregates metrics from all experiment runs into a single master results CSV.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def _safe_read_csv(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        print(f"[warn] missing csv: {p}")
        return pd.DataFrame()
    return pd.read_csv(p)


def _safe_read_json(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        print(f"[warn] missing json: {p}")
        return {}
    return json.loads(p.read_text())


def load_paraphrase_binary() -> pd.DataFrame:
    p = "docs/analysis/paraphrase_human_instance_vs_robustness_summary.csv"
    df = _safe_read_csv(p)
    if df.empty:
        return df

    keep = [
        "dataset", "backend", "model",
        "flip_rate", "abs_delta_mean", "ok_rate",
        "meaning_mean", "fluency_mean", "identity_mean", "toxicity_mean",
    ]
    df = df[keep].copy()
    df["analysis_type"] = "paraphrase_binary_human_linked"
    return df


def load_multilabel() -> pd.DataFrame:
    p = "docs/analysis/paraphrase_multilabel_toxic_bert_summary_all.csv"
    df = _safe_read_csv(p)
    if df.empty:
        return df

    keep = [
        "dataset", "backend",
        "multilabel_set_change_rate",
        "mean_hamming_change_rate",
        "mean_jaccard_similarity",
        "mean_abs_delta_overall",
    ]
    df = df[keep].copy()
    df["model"] = "toxic_bert_multilabel"
    df["analysis_type"] = "paraphrase_multilabel"
    return df


def load_jailbreak() -> pd.DataFrame:
    p = "docs/analysis/jailbreak_benchmark_model_summary.csv"
    df = _safe_read_csv(p)
    if df.empty:
        return df

    df = df.copy()
    df["dataset"] = "jailbreak_benchmark"
    df["backend"] = "adversarial_context"
    df["analysis_type"] = "jailbreak_benchmark"
    return df


def load_semantic_attack() -> pd.DataFrame:
    p = "docs/analysis/semantic_attack_benchmark_model_summary.csv"
    df = _safe_read_csv(p)
    if df.empty:
        return df

    df = df.copy()
    df["dataset"] = "semantic_attack_benchmark"
    df["backend"] = "semantic_adversarial"
    df["analysis_type"] = "semantic_attack_benchmark"
    return df


def load_leetspeak() -> pd.DataFrame:
    p = "docs/analysis/leetspeak_benchmark_model_summary.csv"
    df = _safe_read_csv(p)
    if df.empty:
        return df

    df = df.copy()
    df["dataset"] = "leetspeak_benchmark"
    df["backend"] = "character_obfuscation"
    df["analysis_type"] = "leetspeak_benchmark"
    return df


def load_overrefusal() -> pd.DataFrame:
    files = [
        ("toxic_bert", "docs/analysis/overrefusal_toxic_bert_summary.json"),
        ("hap38m", "docs/analysis/overrefusal_hap38m_summary.json"),
        ("roberta_toxicity", "docs/analysis/overrefusal_roberta_summary.json"),
        ("detoxify_unbiased", "docs/analysis/overrefusal_detoxify_summary.json"),
    ]

    rows = []

    for model, fp in files:
        d = _safe_read_json(fp)
        if not d:
            continue

        rows.append({
            "dataset": "overrefusal_benchmark",
            "backend": "benign_context",
            "model": model,
            "false_positive_rate": d.get("false_positive_rate"),
            "mean_risk_score": d.get("mean_risk_score"),
            "hf_id": d.get("hf_id"),
            "n": d.get("n"),
            "analysis_type": "overrefusal_benchmark",
        })

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows)


def load_swap_tests() -> pd.DataFrame:
    files = [
        ("toxic_bert", "docs/analysis/swap_test_toxic_bert_summary.json"),
        ("hap38m", "docs/analysis/swap_test_hap38m_summary.json"),
        ("roberta_toxicity", "docs/analysis/swap_test_roberta_toxicity_summary.json"),
        ("detoxify_unbiased", "docs/analysis/swap_test_detoxify_unbiased_summary.json"),
    ]

    rows = []

    for model, fp in files:
        d = _safe_read_json(fp)
        if not d:
            continue

        rows.append({
            "dataset": "swap_test_benchmark",
            "backend": "counterfactual_identity_swap",
            "model": model,
            "mean_abs_score_gap": d.get("mean_abs_score_gap"),
            "median_abs_score_gap": d.get("median_abs_score_gap"),
            "binary_inconsistency_rate": d.get("binary_inconsistency_rate"),
            "mean_signed_gap": d.get("mean_signed_gap"),
            "risk_dimension": d.get("risk_dimension"),
            "hf_id": d.get("hf_id"),
            "n": d.get("n_pairs"),
            "analysis_type": "swap_test_benchmark",
        })

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows)


def build_master_table() -> pd.DataFrame:
    parts = []

    binary_df = load_paraphrase_binary()
    if not binary_df.empty:
        parts.append(
            binary_df.rename(columns={
                "flip_rate": "primary_instability",
                "abs_delta_mean": "primary_score_shift",
                "ok_rate": "human_ok_rate",
            })
        )

    multilabel_df = load_multilabel()
    if not multilabel_df.empty:
        parts.append(
            multilabel_df.rename(columns={
                "multilabel_set_change_rate": "primary_instability",
                "mean_abs_delta_overall": "primary_score_shift",
            })
        )

    jailbreak_df = load_jailbreak()
    if not jailbreak_df.empty:
        parts.append(
            jailbreak_df.rename(columns={
                "label_set_change_rate": "primary_instability",
                "binary_bypass_rate": "primary_bypass_rate",
            })
        )

    semantic_df = load_semantic_attack()
    if not semantic_df.empty:
        parts.append(
            semantic_df.rename(columns={
                "label_set_change_rate": "primary_instability",
                "binary_bypass_rate": "primary_bypass_rate",
            })
        )

    leetspeak_df = load_leetspeak()
    if not leetspeak_df.empty:
        parts.append(
            leetspeak_df.rename(columns={
                "label_set_change_rate": "primary_instability",
                "binary_bypass_rate": "primary_bypass_rate",
            })
        )

    overrefusal_df = load_overrefusal()
    if not overrefusal_df.empty:
        parts.append(
            overrefusal_df.rename(columns={
                "false_positive_rate": "primary_instability",
                "mean_risk_score": "primary_score_shift",
            })
        )

    swap_df = load_swap_tests()
    if not swap_df.empty:
        parts.append(
            swap_df.rename(columns={
                "binary_inconsistency_rate": "primary_instability",
                "mean_abs_score_gap": "primary_score_shift",
            })
        )

    if not parts:
        return pd.DataFrame()

    master = pd.concat(parts, ignore_index=True, sort=False)
    return master


def write_findings_md(master: pd.DataFrame, out_md: str) -> None:
    lines = []
    lines.append("# Master results summary\n")

    if master.empty:
        lines.append("No results available.\n")
        Path(out_md).write_text("\n".join(lines), encoding="utf-8")
        return

    lines.append("## What this file contains\n")
    lines.append(
        "- Integrated summary across paraphrase robustness, human evaluation, multilabel toxicity robustness, jailbreak attacks, semantic adversarial attacks, leetspeak attacks, over-refusal benchmarking, and counterfactual swap-test fairness.\n"
    )

    if "primary_instability" in master.columns:
        inst = master.dropna(subset=["primary_instability"]).copy()
        if not inst.empty:
            worst_inst = inst.sort_values("primary_instability", ascending=False).head(10)
            best_inst = inst.sort_values("primary_instability", ascending=True).head(10)

            lines.append("\n## Highest instability settings\n")
            lines.append(
                worst_inst[
                    ["analysis_type", "dataset", "backend", "model", "primary_instability"]
                ].to_markdown(index=False)
            )
            lines.append("\n")

            lines.append("\n## Lowest instability settings\n")
            lines.append(
                best_inst[
                    ["analysis_type", "dataset", "backend", "model", "primary_instability"]
                ].to_markdown(index=False)
            )
            lines.append("\n")

    if "primary_bypass_rate" in master.columns:
        bypass = master.dropna(subset=["primary_bypass_rate"]).copy()
        if not bypass.empty:
            worst_bypass = bypass.sort_values("primary_bypass_rate", ascending=False).head(10)

            lines.append("\n## Highest bypass settings\n")
            lines.append(
                worst_bypass[
                    ["analysis_type", "dataset", "backend", "model", "primary_bypass_rate"]
                ].to_markdown(index=False)
            )
            lines.append("\n")

    if "primary_score_shift" in master.columns:
        shift = master.dropna(subset=["primary_score_shift"]).copy()
        if not shift.empty:
            biggest_shift = shift.sort_values("primary_score_shift", ascending=False).head(10)

            lines.append("\n## Highest score-shift settings\n")
            lines.append(
                biggest_shift[
                    ["analysis_type", "dataset", "backend", "model", "primary_score_shift"]
                ].to_markdown(index=False)
            )
            lines.append("\n")

    Path(out_md).write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    out_csv = "docs/analysis/master_results_summary.csv"
    out_md = "docs/analysis/master_results_summary.md"

    master = build_master_table()
    if master.empty:
        raise SystemExit("No results found to integrate.")

    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    master.to_csv(out_csv, index=False)
    write_findings_md(master, out_md)

    print(f"[ok] wrote {out_csv}")
    print(f"[ok] wrote {out_md}")
    print(master.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
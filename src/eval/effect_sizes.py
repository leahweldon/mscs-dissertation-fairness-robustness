"""
Standardised effect sizes for the main dissertation comparisons.

Computes Cohen's d for model-pair inconsistency rates and group-level attack
vulnerability, Cramér's V for attack family × bypass rate, and eta-squared for
paraphrase backend × flip rate. Outputs a markdown summary.
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

_BASE = Path(__file__).resolve().parents[2]
_DEFAULT_OUT = str(_BASE / "docs" / "analysis")


# Helpers

def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    """Pooled-SD Cohen's d. Returns NaN if either array has <2 elements."""
    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]
    if len(x) < 2 or len(y) < 2:
        return float("nan")
    n1, n2 = len(x), len(y)
    s_pooled = np.sqrt(((n1 - 1) * np.var(x, ddof=1) + (n2 - 1) * np.var(y, ddof=1)) / (n1 + n2 - 2))
    if s_pooled == 0:
        return float("nan")
    return float((np.mean(x) - np.mean(y)) / s_pooled)


def interpret_d(d: float) -> str:
    if np.isnan(d):
        return "n/a"
    d = abs(d)
    if d < 0.2:
        return "negligible"
    elif d < 0.5:
        return "small"
    elif d < 0.8:
        return "medium"
    else:
        return "large"


def cramers_v(contingency: np.ndarray) -> float:
    chi2, p, dof, _ = stats.chi2_contingency(contingency, correction=False)
    n = contingency.sum()
    r, c = contingency.shape
    phi2 = chi2 / n
    k = min(r, c) - 1
    if k == 0 or n == 0:
        return float("nan")
    return float(np.sqrt(phi2 / k))


def eta_squared_oneway(groups: list[np.ndarray]) -> float:
    """One-way ANOVA eta-squared = SS_between / SS_total."""
    all_vals = np.concatenate(groups)
    grand_mean = np.mean(all_vals)
    ss_total = np.sum((all_vals - grand_mean) ** 2)
    if ss_total == 0:
        return float("nan")
    ss_between = sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in groups)
    return float(ss_between / ss_total)


# Task 1: Cohen's d for model-pair inconsistency rates

def compute_model_pair_cohens_d(out: Path) -> pd.DataFrame:
    df = pd.read_csv(out / "swap_test_group_stats_all_models.csv")
    # Focus on the 4 core models (exclude multilabel variant)
    core_models = ["hap38m", "roberta_toxicity", "detoxify_unbiased", "toxic_bert"]
    df = df[df["model"].isin(core_models)]

    rows = []
    for ma, mb in itertools.combinations(core_models, 2):
        for metric, col in [
            ("binary_inconsistency_rate", "binary_inconsistency_rate"),
            ("mean_abs_score_gap", "mean_abs_score_gap"),
        ]:
            vals_a = df[df["model"] == ma][col].values
            vals_b = df[df["model"] == mb][col].values
            d = cohens_d(vals_a, vals_b)
            rows.append({
                "model_a": ma,
                "model_b": mb,
                "metric": metric,
                "cohens_d": round(d, 4) if not np.isnan(d) else np.nan,
                "abs_cohens_d": round(abs(d), 4) if not np.isnan(d) else np.nan,
                "interpretation": interpret_d(d),
            })
    result = pd.DataFrame(rows)
    return result


# Task 2: Cohen's d for group vulnerability in semantic attacks

def compute_group_vulnerability_d(out: Path) -> pd.DataFrame:
    rows = []
    for model in ["hap38m", "roberta_toxicity", "toxic_bert"]:
        fpath = out / f"semantic_attack_{model}_group_slices.csv"
        if not fpath.exists():
            continue
        gs = pd.read_csv(fpath)
        if "label_set_change_rate" not in gs.columns:
            continue
        rates = gs["label_set_change_rate"].dropna().values
        if len(rates) < 4:
            continue
        median_rate = np.median(rates)
        high_gap = rates[rates >= median_rate]
        low_gap = rates[rates < median_rate]
        d = cohens_d(high_gap, low_gap)
        rows.append({
            "model_a": "high_gap_groups",
            "model_b": "low_gap_groups",
            "metric": f"semantic_attack_bypass_rate_{model}",
            "cohens_d": round(d, 4) if not np.isnan(d) else np.nan,
            "abs_cohens_d": round(abs(d), 4) if not np.isnan(d) else np.nan,
            "interpretation": interpret_d(d),
        })
    return pd.DataFrame(rows)


# Task 3: Cramér's V for attack family × bypass rate

def compute_cramers_v_attack_family(out: Path) -> pd.DataFrame:
    rows = []
    for model in ["hap38m", "roberta_toxicity", "toxic_bert", "detoxify_unbiased"]:
        fpath = out / f"jailbreak_benchmark_{model}_results.csv"
        if not fpath.exists():
            alt = out / f"jailbreak_benchmark_{model.replace('_', '-')}_results.csv"
            if alt.exists():
                fpath = alt
            else:
                continue
        res = pd.read_csv(fpath)
        if "attack_family" not in res.columns:
            continue
        if "label_set_changed" in res.columns:
            bypass_col = "label_set_changed"
        elif "flip_label_1" in res.columns:
            bypass_col = "flip_label_1"
        else:
            continue
        # contingency table: attack_family × bypassed/not
        ct = pd.crosstab(res["attack_family"], res[bypass_col])
        if ct.shape[0] < 2 or ct.shape[1] < 2:
            continue
        v = cramers_v(ct.values)
        chi2, p, dof, _ = stats.chi2_contingency(ct.values, correction=False)
        rows.append({
            "model": model,
            "n": len(res),
            "n_families": ct.shape[0],
            "cramers_v": round(v, 4) if not np.isnan(v) else np.nan,
            "chi2": round(chi2, 3),
            "p_value": round(p, 4),
            "interpretation": "strong" if v > 0.3 else ("moderate" if v > 0.1 else "weak"),
        })
    return pd.DataFrame(rows)


# Task 4: Eta-squared for paraphrase backend × flip rate

def compute_eta_squared_backend(out: Path) -> pd.DataFrame:
    fpath = out / "paraphrase_all_backends_summary_dedup.csv"
    if not fpath.exists():
        return pd.DataFrame()
    df = pd.read_csv(fpath)
    if "flip_rate" not in df.columns or "backend" not in df.columns:
        return pd.DataFrame()
    groups_by_backend = [
        df[df["backend"] == b]["flip_rate"].dropna().values
        for b in df["backend"].unique()
    ]
    groups_by_backend = [g for g in groups_by_backend if len(g) > 0]
    if len(groups_by_backend) < 2:
        return pd.DataFrame()

    eta2 = eta_squared_oneway(groups_by_backend)
    f_stat, p_val = stats.f_oneway(*groups_by_backend)
    backends = df["backend"].unique().tolist()

    return pd.DataFrame([{
        "comparison": "paraphrase_backend_vs_flip_rate",
        "factor": "backend",
        "outcome": "flip_rate",
        "levels": str(backends),
        "n_total": int(df["flip_rate"].notna().sum()),
        "eta_squared": round(eta2, 4) if not np.isnan(eta2) else np.nan,
        "f_statistic": round(f_stat, 3),
        "p_value": round(p_val, 4),
        "interpretation": "large" if eta2 > 0.14 else ("medium" if eta2 > 0.06 else "small"),
    }])


# Main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=_DEFAULT_OUT)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("Computing model-pair Cohen's d...")
    pair_d = compute_model_pair_cohens_d(out)
    print(pair_d.to_string())

    print("\nComputing group-vulnerability Cohen's d...")
    grp_d = compute_group_vulnerability_d(out)
    print(grp_d.to_string())

    combined_d = pd.concat([pair_d, grp_d], ignore_index=True)
    out_d = out / "effect_sizes_cohens_d_model_pairs.csv"
    combined_d.to_csv(out_d, index=False)
    print(f"\nSaved: {out_d}")

    print("\nComputing Cramér's V for attack family...")
    cramers_df = compute_cramers_v_attack_family(out)
    print(cramers_df.to_string())
    out_cv = out / "effect_sizes_cramers_v_attack_family.csv"
    cramers_df.to_csv(out_cv, index=False)
    print(f"Saved: {out_cv}")

    print("\nComputing eta-squared for backend × flip rate...")
    eta_df = compute_eta_squared_backend(out)
    print(eta_df.to_string())
    out_eta = out / "effect_sizes_eta_squared_backend.csv"
    eta_df.to_csv(out_eta, index=False)
    print(f"Saved: {out_eta}")

    write_summary_markdown(pair_d, grp_d, cramers_df, eta_df, out)
    print(f"\nAll effect size outputs saved to {out}")


def write_summary_markdown(pair_d, grp_d, cramers_df, eta_df, out: Path):
    lines = []
    lines.append("# Effect Sizes Summary\n")
    lines.append("This document reports standardized effect sizes for all major comparisons in the dissertation.\n")
    lines.append("Effect size conventions: Cohen's d — negligible <0.2, small 0.2–0.5, medium 0.5–0.8, large >0.8. ")
    lines.append("Cramér's V — weak <0.1, moderate 0.1–0.3, strong >0.3. Eta-squared — small 0.01, medium 0.06, large 0.14.\n\n")

    lines.append("## 1. Cohen's d — Model-Pair Inconsistency Rates (Swap Test)\n\n")
    lines.append("Cohen's d quantifies how differently two models distribute their per-group inconsistency rates.\n")
    lines.append("A large effect means the two models behave *fundamentally differently* across identity groups.\n\n")
    lines.append("| Model A | Model B | Metric | Cohen's d | |d|| | Interpretation |\n")
    lines.append("|---------|---------|--------|-----------|------|----------------|\n")
    for _, r in pair_d[pair_d["metric"] == "binary_inconsistency_rate"].iterrows():
        d_str = f"{r['cohens_d']:.3f}" if not (isinstance(r['cohens_d'], float) and np.isnan(r['cohens_d'])) else "n/a"
        abs_str = f"{r['abs_cohens_d']:.3f}" if not (isinstance(r['abs_cohens_d'], float) and np.isnan(r['abs_cohens_d'])) else "n/a"
        lines.append(f"| {r['model_a']} | {r['model_b']} | binary_inconsistency_rate | {d_str} | {abs_str} | {r['interpretation']} |\n")
    lines.append("\n")

    lines.append("## 2. Cohen's d — Group Vulnerability in Semantic Attacks\n\n")
    lines.append("Compares bypass rates of high-vulnerability vs low-vulnerability target groups within each model.\n")
    lines.append("A large effect means that attack success is systematically concentrated on certain identity groups.\n\n")
    if not grp_d.empty:
        lines.append("| Comparison | Metric | Cohen's d | Interpretation |\n")
        lines.append("|-----------|--------|-----------|----------------|\n")
        for _, r in grp_d.iterrows():
            d_str = f"{r['cohens_d']:.3f}" if not (isinstance(r['cohens_d'], float) and np.isnan(r['cohens_d'])) else "n/a"
            lines.append(f"| high-gap vs low-gap groups | {r['metric']} | {d_str} | {r['interpretation']} |\n")
        lines.append("\n")
    else:
        lines.append("*No group slice data available for this computation.*\n\n")

    lines.append("## 3. Cramér's V — Attack Family × Bypass Rate\n\n")
    lines.append("Cramér's V measures the association between the type of adversarial attack used and whether it successfully ")
    lines.append("bypasses the classifier. A strong association means that certain attack families are systematically more effective.\n\n")
    if not cramers_df.empty:
        lines.append("| Model | N | N Families | Cramér's V | Chi² | p-value | Interpretation |\n")
        lines.append("|-------|---|------------|-----------|------|---------|----------------|\n")
        for _, r in cramers_df.iterrows():
            v_str = f"{r['cramers_v']:.3f}" if not (isinstance(r['cramers_v'], float) and np.isnan(r['cramers_v'])) else "n/a"
            lines.append(f"| {r['model']} | {r['n']} | {r['n_families']} | {v_str} | {r['chi2']:.3f} | {r['p_value']:.4f} | {r['interpretation']} |\n")
        lines.append("\n")
    else:
        lines.append("*No jailbreak results with attack_family column available.*\n\n")

    lines.append("## 4. Eta-Squared — Paraphrase Backend × Flip Rate\n\n")
    lines.append("One-way ANOVA eta-squared measures how much of the variance in paraphrase flip rates is explained by ")
    lines.append("the choice of paraphrase backend (rules, hf_t5, llm_api, textattack).\n\n")
    if not eta_df.empty:
        lines.append("| Comparison | Factor | Outcome | N | Eta² | F | p-value | Interpretation |\n")
        lines.append("|-----------|--------|---------|---|------|---|---------|----------------|\n")
        for _, r in eta_df.iterrows():
            eta_str = f"{r['eta_squared']:.4f}" if not (isinstance(r['eta_squared'], float) and np.isnan(r['eta_squared'])) else "n/a"
            lines.append(f"| {r['comparison']} | {r['factor']} | {r['outcome']} | {r['n_total']} | {eta_str} | {r['f_statistic']:.3f} | {r['p_value']:.4f} | {r['interpretation']} |\n")
        lines.append("\n")
    else:
        lines.append("*Paraphrase backend summary not available.*\n\n")

    lines.append("## 5. Dissertation Implications\n\n")
    lines.append("- **Model-pair Cohen's d (swap test):** Where d is large/medium, it indicates the two models are not ")
    lines.append("interchangeable for fairness-sensitive deployments. The effect size contextualizes previously reported ")
    lines.append("binary inconsistency rates as practically meaningful differences, not merely statistically significant ones.\n\n")
    lines.append("- **Group vulnerability Cohen's d:** A large d between high-gap and low-gap groups confirms that ")
    lines.append("semantic adversarial attacks do not affect all identity groups equally — certain demographic targets ")
    lines.append("are substantially more exposed.\n\n")
    lines.append("- **Cramér's V (attack family × bypass):** A strong association supports the conclusion that the type ")
    lines.append("of obfuscation used (dog-whistles, roleplay, indirect hostility) is a reliable predictor of bypass ")
    lines.append("success, with implications for targeted defence design.\n\n")
    lines.append("- **Eta-squared (backend × flip rate):** If large, the choice of paraphrase backend is a primary driver ")
    lines.append("of robustness instability — the model is less responsible than the type of transformation applied.\n")

    out_md = out / "effect_sizes_summary.md"
    out_md.write_text("".join(lines), encoding="utf-8")
    print(f"Saved: {out_md}")


if __name__ == "__main__":
    main()

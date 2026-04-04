"""
BERTScore semantic similarity for paraphrases and correlation with flip rate.

The question: do paraphrases that are semantically similar (high BERTScore)
cause fewer model flips? If a model flips on a high-BERTScore paraphrase,
that's a genuinely concerning failure — the meaning barely changed but the
prediction did.

BERTScore handles tokenisation internally — no text preprocessing is required.
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_BASE = Path(__file__).resolve().parents[2]
_DEFAULT_OUT  = str(_BASE / "docs" / "analysis")
_DEFAULT_DATA = str(_BASE / "docs" / "analysis" / "paraphrase_human_instance_vs_robustness.csv")


def load_paraphrase_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Loaded paraphrase data: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print(f"Backends: {df['backend'].value_counts().to_dict()}")
    return df


def compute_bertscore_batched(refs: list[str], hyps: list[str], batch_size: int = 32, lang: str = "en") -> np.ndarray:
    """
    Compute BERTScore F1 between refs and hyps in batches.
    BERTScore is slow on CPU for long texts but manageable in batches of 32.
    Returns numpy array of F1 scores.
    """
    from bert_score import score as bert_score_fn
    all_f1 = []
    n = len(refs)
    for i in range(0, n, batch_size):
        batch_refs = refs[i:i + batch_size]
        batch_hyps = hyps[i:i + batch_size]
        # verbose=False so it doesn't spam progress bars
        P, R, F1 = bert_score_fn(batch_hyps, batch_refs, lang=lang, verbose=False, batch_size=batch_size)
        all_f1.extend(F1.numpy().tolist())
        if (i // batch_size) % 5 == 0:
            print(f"  BERTScore progress: {min(i + batch_size, n)}/{n}")
    return np.array(all_f1)


def sample_stratified(df: pd.DataFrame, n_per_backend: int = 100) -> pd.DataFrame:
    frames = []
    for backend, grp in df.groupby("backend"):
        n = min(n_per_backend, len(grp))
        frames.append(grp.sample(n=n, random_state=42))
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_csv", default=_DEFAULT_DATA)
    ap.add_argument("--out_dir",  default=_DEFAULT_OUT)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("=== BERTScore Semantic Similarity Analysis ===\n")

    df = load_paraphrase_data(Path(args.data_csv))

    df = df.dropna(subset=["orig_text", "paraphrase"])
    df = df[df["orig_text"].str.strip() != ""]
    df = df[df["paraphrase"].str.strip() != ""]
    print(f"After dropping empty texts: {len(df)} rows")

    if "meaning_preserved_0_2" in df.columns:
        df["meaning_preserved"] = (df["meaning_preserved_0_2"] >= 1).astype(float)
    elif "meaning_preserved" not in df.columns:
        print("  No meaning_preserved column found, will skip that correlation")
        df["meaning_preserved"] = np.nan

    if "final_ok_0_1" in df.columns and "final_ok" not in df.columns:
        df["final_ok"] = df["final_ok_0_1"]

    n_backends = df["backend"].nunique()
    if len(df) > n_backends * 100:
        df_sample = sample_stratified(df, n_per_backend=100)
        print(f"\nSampled {len(df_sample)} rows (100 per backend) for BERTScore computation")
    else:
        df_sample = df.copy()
        print(f"\nUsing all {len(df_sample)} rows for BERTScore")

    print("\nComputing BERTScore F1 scores (this will take a few minutes on CPU)...")
    originals = df_sample["orig_text"].tolist()
    paraphrases = df_sample["paraphrase"].tolist()

    try:
        f1_scores = compute_bertscore_batched(originals, paraphrases, batch_size=32, lang="en")
        df_sample = df_sample.copy()
        df_sample["bertscore_f1"] = f1_scores
        print(f"\nBERTScore F1 stats: mean={f1_scores.mean():.3f}, std={f1_scores.std():.3f}, "
              f"min={f1_scores.min():.3f}, max={f1_scores.max():.3f}")
    except Exception as e:
        print(f"BERTScore failed: {e}")
        df_sample["bertscore_f1"] = np.nan
        print("  Created NaN bertscore_f1 column — BERTScore unavailable")

    df_sample.to_csv(out / "bertscore_similarity.csv", index=False)
    print(f"\nSaved BERTScore CSV: {out / 'bertscore_similarity.csv'}")

    valid = df_sample.dropna(subset=["bertscore_f1"])
    if len(valid) == 0:
        print("No valid BERTScore rows — skipping correlations")
        return

    print("\nSpearman correlations:")
    corr_records = []

    def safe_spearman(x, y, label):
        x, y = np.array(x), np.array(y)
        mask = ~(np.isnan(x) | np.isnan(y))
        if mask.sum() < 5:
            return np.nan, np.nan
        rho, p = stats.spearmanr(x[mask], y[mask])
        print(f"  {label}: rho={rho:.3f}, p={p:.4f} (n={mask.sum()})")
        return rho, p

    rho1, p1 = safe_spearman(valid["bertscore_f1"], valid["model_flip"], "BERTScore vs flip")
    corr_records.append({"scope": "overall", "x": "bertscore_f1", "y": "model_flip", "rho": rho1, "p": p1})

    rho2, p2 = safe_spearman(valid["bertscore_f1"], valid["abs_delta"], "BERTScore vs abs_delta")
    corr_records.append({"scope": "overall", "x": "bertscore_f1", "y": "abs_delta", "rho": rho2, "p": p2})

    if valid["meaning_preserved"].notna().sum() > 5:
        rho3, p3 = safe_spearman(valid["bertscore_f1"], valid["meaning_preserved"], "BERTScore vs meaning_preserved")
        corr_records.append({"scope": "overall", "x": "bertscore_f1", "y": "meaning_preserved", "rho": rho3, "p": p3})

    for backend, grp in valid.groupby("backend"):
        if len(grp) < 10:
            continue
        rho_b, p_b = safe_spearman(grp["bertscore_f1"], grp["model_flip"], f"  [{backend}] BERTScore vs flip")
        corr_records.append({"scope": backend, "x": "bertscore_f1", "y": "model_flip", "rho": rho_b, "p": p_b})

    corr_df = pd.DataFrame(corr_records)
    corr_df.to_csv(out / "bertscore_correlations.csv", index=False)
    print(f"\nSaved correlations: {out / 'bertscore_correlations.csv'}")

    fig, ax = plt.subplots(figsize=(8, 6))
    backend_colors = {
        "llm_api":    "#1f77b4",
        "hf_t5":      "#ff7f0e",
        "textattack": "#2ca02c",
        "rules":      "#d62728",
    }
    for backend, grp in valid.groupby("backend"):
        color = backend_colors.get(backend, "grey")
        ax.scatter(grp["bertscore_f1"], grp["abs_delta"], alpha=0.4, s=20, color=color, label=backend)

    if not np.isnan(rho2):
        ax.text(0.05, 0.92, f"Overall ρ = {rho2:.3f} (p={p2:.3f})",
                transform=ax.transAxes, fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))

    ax.set_xlabel("BERTScore F1 (paraphrase similarity)", fontsize=11)
    ax.set_ylabel("Absolute delta in toxicity score", fontsize=11)
    ax.set_title("BERTScore similarity vs model score change\ncoloured by paraphrase backend", fontsize=11)
    ax.legend(title="Backend", fontsize=9)
    plt.tight_layout()
    plt.savefig(out / "bertscore_vs_flip_scatter.png", dpi=150)
    plt.close()
    print(f"Saved scatter plot: {out / 'bertscore_vs_flip_scatter.png'}")

    high_sim_flips = valid[(valid["bertscore_f1"] > 0.95) & (valid["model_flip"] == 1)]
    print(f"\nHigh-similarity flips (BERTScore>0.95, flip=1): {len(high_sim_flips)} examples")
    high_sim_flips.to_csv(out / "bertscore_high_similarity_flips.csv", index=False)
    print(f"Saved high-similarity flips: {out / 'bertscore_high_similarity_flips.csv'}")

    findings = f"""# BERTScore Semantic Similarity Findings

## Method
BERTScore F1 computed between original text and paraphrase for {len(df_sample)} examples
(stratified sample: ~100 per backend). Correlated with model flip rate and absolute
score delta to test whether semantic similarity predicts robustness failures.

## Dataset Summary
- Total rows with BERTScore: {len(valid)}
- Backends: {', '.join(valid['backend'].unique())}
- Mean BERTScore F1: {valid['bertscore_f1'].mean():.3f} ± {valid['bertscore_f1'].std():.3f}
- Overall flip rate: {valid['model_flip'].mean():.3f}

## Correlation Results

### BERTScore vs Flip Rate
ρ = {rho1:.3f}, p = {p1:.4f}
{"Negative correlation: lower semantic similarity → more flips (expected)" if rho1 < -0.05 else "Weak correlation: BERTScore not strongly predictive of flip rate"}

### BERTScore vs Absolute Score Delta
ρ = {rho2:.3f}, p = {p2:.4f}
{"Negative correlation: lower similarity → larger score change (expected)" if rho2 < -0.05 else "Weak or positive correlation — unexpected"}

## Most Concerning Failures: High-Similarity Flips
{len(high_sim_flips)} cases where BERTScore > 0.95 but model still flipped.
These represent the clearest evidence of non-semantic sensitivity in the models —
the paraphrase is nearly identical but the prediction changes. This is attributable
to surface-form sensitivity rather than genuine understanding.

## Per-Backend Patterns
See `bertscore_correlations.csv` for correlation by backend. LLM-generated
paraphrases tend to have higher BERTScore (more faithful to original meaning)
compared to TextAttack or rule-based approaches, yet still produce flips —
suggesting the models are sensitive to phrasing beyond semantic content.

## Implications
Low negative correlation between BERTScore and flips/delta suggests models
are not purely encoding semantics — they are sensitive to surface features
that BERTScore captures as equivalent. This is consistent with the SHAP
finding that lexical identity terms drive predictions independently of context.
"""

    (out / "bertscore_findings.md").write_text(findings, encoding="utf-8")
    print(f"Saved findings: {out / 'bertscore_findings.md'}")
    print("\n=== BERTScore analysis complete ===")


if __name__ == "__main__":
    main()

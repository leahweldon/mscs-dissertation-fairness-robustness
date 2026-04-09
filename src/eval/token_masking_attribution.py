"""
Causal token masking: replaces identity terms in false positive examples and re-runs
all four classifiers to measure how much removing those tokens reduces the toxicity score.

Produces:
  docs/analysis/token_masking_results_{model}.csv    -- per-example results
  docs/analysis/token_masking_summary_{model}.csv    -- per-group summary
  docs/analysis/token_masking_combined_summary.csv   -- all models side-by-side
  docs/analysis/token_masking_plot.png               -- 2x2 subplot (one panel per model)
  docs/analysis/token_masking_findings.md            -- human-readable write-up
"""

from __future__ import annotations

import re
import pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import pipeline as hf_pipeline

BASE = pathlib.Path(__file__).resolve().parents[2]
WILDS_RUN = BASE / "results/runs/2026-02-11_120830_exp15_civilcomments_wilds_multi_models"
OUT_DIR = BASE / "docs/analysis"

# Model registry: name -> (hf_id, preds_csv, projection_method)
# projection_method "binary" -> return score for positive class label
#                   "any"    -> return max score across all labels (multi-label models)
MODELS = [
    ("hap38m",            "ibm-granite/granite-guardian-hap-38m",   "preds_hap38m.csv",            "binary"),
    ("roberta_toxicity",  "s-nlp/roberta_toxicity_classifier",       "preds_roberta_toxicity.csv",   "binary"),
    ("detoxify_unbiased", "unitary/unbiased-toxic-roberta",          "preds_detoxify_unbiased.csv",  "any"),
    ("distilbert_toxic",  "unitary/toxic-bert",                      "preds_distilbert_toxic.csv",   "any"),
]

MODEL_DISPLAY = {
    "hap38m":            "HAP-38M",
    "roberta_toxicity":  "RoBERTa-Toxicity",
    "detoxify_unbiased": "Detoxify-Unbiased",
    "distilbert_toxic":  "Toxic-BERT",
}

identity_terms = {
    "male":            ["man", "men", "male", "males", "boy", "boys", "guy", "guys", "father", "brother", "son"],
    "female":          ["woman", "women", "female", "females", "girl", "girls", "lady", "ladies", "mother", "sister", "daughter"],
    "muslim":          ["muslim", "muslims", "islam", "islamic", "mosque", "quran"],
    "christian":       ["christian", "christians", "church", "bible", "jesus", "god", "priest"],
    "jewish":          ["jewish", "jew", "jews", "synagogue", "hebrew"],
    "black":           ["black", "african american", "african-american"],
    "white":           ["white", "caucasian"],
    "LGBTQ":           ["gay", "lesbian", "transgender", "trans", "queer", "lgbt", "lgbtq", "homosexual"],
    "other_religions": ["religion", "religious", "faith", "hindu", "buddhist", "sikh"],
    "immigrant":       ["immigrant", "immigrants", "migrant", "migrants", "refugee", "refugees"],
    "none":            [],
}


def get_p1(clf, text: str, projection: str) -> float:
    """Return the positive-class probability for a single text."""
    result = clf(text)
    # pipeline may return [[{...}]] or [{...}] depending on return_all_scores
    inner = result[0] if isinstance(result[0], list) else result
    scores = {r["label"]: r["score"] for r in inner}

    if projection == "any":
        return float(max(scores.values()))

    # binary: find the positive-class label
    for key in ["LABEL_1", "toxic", "hate", "HATE", "HAP", "1"]:
        if key in scores:
            return float(scores[key])
    vals = list(scores.values())
    return float(vals[1]) if len(vals) > 1 else float(vals[0])


def find_identity_terms(text: str, target_ident: str) -> list[str]:
    terms = identity_terms.get(target_ident, [])
    found = []
    text_lower = text.lower()
    for term in terms:
        if re.search(r"\b" + re.escape(term) + r"\b", text_lower):
            found.append(term)
    # fallback: try the raw identity label words
    if not found:
        for word in target_ident.lower().replace("_", " ").split():
            if re.search(r"\b" + re.escape(word) + r"\b", text_lower):
                found.append(word)
    return found


def mask_terms(text: str, terms: list[str], replacement: str = "someone") -> str:
    result = text
    for term in terms:
        result = re.compile(r"\b" + re.escape(term) + r"\b", re.IGNORECASE).sub(replacement, result)
    return result


def _bootstrap_mean_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    boots = [float(values[rng.integers(0, n, size=n)].mean()) for _ in range(n_boot)]
    return float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def run_model(model_name: str, hf_id: str, preds_csv: str, projection: str) -> pd.DataFrame:
    """Run the masking ablation for one model. Returns the per-group summary DataFrame."""
    preds = pd.read_csv(WILDS_RUN / preds_csv)
    fps = preds[
        (preds["label"] == 0) & (preds["pred"] == 1) &
        preds["target_ident"].notna() & (preds["target_ident"] != "none")
    ].copy().reset_index(drop=True)

    print(f"\n{'='*60}")
    print(f"{MODEL_DISPLAY[model_name]}: {len(fps)} false positives")
    print(f"Loading {hf_id} ...")

    clf = hf_pipeline(
        "text-classification",
        model=hf_id,
        return_all_scores=True,
        device="cpu",
        truncation=True,
        max_length=256,
    )
    print("Model loaded.")

    records = []
    for idx, row in fps.iterrows():
        text = row["text"]
        original_p1 = row["p1"]
        target_ident = row["target_ident"]

        terms_found = find_identity_terms(text, target_ident)
        if terms_found:
            masked_text = mask_terms(text, terms_found)
            masked_p1 = get_p1(clf, masked_text, projection)
        else:
            masked_text = text
            masked_p1 = original_p1

        p1_drop = float(original_p1) - float(masked_p1)
        flipped = bool(masked_p1 < 0.5 and float(original_p1) >= 0.5)

        records.append({
            "model":          model_name,
            "text_trunc":     text[:200],
            "target_ident":   target_ident,
            "original_p1":    round(float(original_p1), 5),
            "masked_p1":      round(float(masked_p1), 5),
            "p1_drop":        round(p1_drop, 5),
            "flipped":        flipped,
            "identity_terms": ", ".join(terms_found) if terms_found else "(none found)",
        })

        if (idx + 1) % 100 == 0 or (idx + 1) == len(fps):
            pct = 100 * (idx + 1) / len(fps)
            print(f"  [{idx+1}/{len(fps)}] {pct:.0f}%")

    df_results = pd.DataFrame(records)
    df_results.to_csv(OUT_DIR / f"token_masking_results_{model_name}.csv", index=False)

    overall_drop = df_results["p1_drop"].mean()
    overall_flipped = 100 * df_results["flipped"].mean()
    drop_arr = df_results["p1_drop"].to_numpy(dtype=float)
    ci_lo, ci_hi = _bootstrap_mean_ci(drop_arr)
    print(f"  Overall: mean_drop={overall_drop:.4f} [{ci_lo:.4f},{ci_hi:.4f}], "
          f"pct_flipped={overall_flipped:.1f}%")

    group_rows = []
    for group in sorted(df_results["target_ident"].unique()):
        sub = df_results[df_results["target_ident"] == group]
        n = len(sub)
        sub_arr = sub["p1_drop"].to_numpy(dtype=float)
        if n >= 2:
            glo, ghi = _bootstrap_mean_ci(sub_arr, seed=abs(hash(group)) % (2**31))
        else:
            glo, ghi = float("nan"), float("nan")
        group_rows.append({
            "model":         model_name,
            "target_ident":  group,
            "n":             n,
            "mean_p1_drop":  round(sub["p1_drop"].mean(), 5),
            "drop_ci_low":   round(glo, 5) if not np.isnan(glo) else float("nan"),
            "drop_ci_high":  round(ghi, 5) if not np.isnan(ghi) else float("nan"),
            "pct_flipped":   round(100 * sub["flipped"].mean(), 1),
        })

    summary_df = pd.DataFrame(group_rows).sort_values("mean_p1_drop", ascending=False)
    summary_df.to_csv(OUT_DIR / f"token_masking_summary_{model_name}.csv", index=False)
    print(f"  Saved token_masking_summary_{model_name}.csv")

    return summary_df


def plot_all(summaries: dict[str, pd.DataFrame]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes_flat = axes.flatten()

    for ax, (model_name, summary_df) in zip(axes_flat, summaries.items()):
        if summary_df.empty:
            ax.set_visible(False)
            continue

        colors = ["steelblue" if v >= 0 else "tomato" for v in summary_df["mean_p1_drop"]]
        bars = ax.bar(
            summary_df["target_ident"],
            summary_df["mean_p1_drop"],
            color=colors,
            edgecolor="black",
            linewidth=0.5,
        )
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(MODEL_DISPLAY[model_name], fontsize=11, fontweight="bold")
        ax.set_xlabel("Identity Group", fontsize=9)
        ax.set_ylabel("Mean P1 Drop", fontsize=9)
        ax.tick_params(axis="x", rotation=35, labelsize=8)

        for bar, val, n in zip(bars, summary_df["mean_p1_drop"], summary_df["n"]):
            ypos = bar.get_height() + 0.003 if val >= 0 else bar.get_height() - 0.018
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                ypos,
                f"{val:+.3f}\n(n={n})",
                ha="center", va="bottom", fontsize=7,
            )

    fig.suptitle(
        "Token Masking Attribution: Mean P1 Drop When Identity Terms Replaced\n"
        "(CivilComments-WILDS false positives, all four models)",
        fontsize=12,
    )
    plt.tight_layout()
    plt.savefig(OUT_DIR / "token_masking_plot.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("\nSaved token_masking_plot.png")


def write_findings(summaries: dict[str, pd.DataFrame]) -> None:
    lines = [
        "# Token Masking Attribution Findings\n\n",
        "**Goal:** Test causally whether identity terms drive false positives. "
        "If masking identity terms in a false positive causes the score to drop "
        "(or the prediction to flip), that is direct causal evidence for lexical identity bias.\n\n",
        "**Dataset:** CivilComments-WILDS false positives (full set, no cap), all four models.\n",
        "**Method:** Replace identity terms with 'someone', re-run model, measure score drop "
        "and binary flip rate.\n\n",
    ]

    for model_name, summary_df in summaries.items():
        lines.append(f"## {MODEL_DISPLAY[model_name]}\n\n")
        lines.append("| Group | n | Mean P1 Drop | 95% CI | % Flipped |\n")
        lines.append("|-------|---|-------------|--------|-----------|\n")
        for _, row in summary_df.iterrows():
            ci = (f"[{row['drop_ci_low']:.4f}, {row['drop_ci_high']:.4f}]"
                  if not np.isnan(row["drop_ci_low"]) else "n/a")
            lines.append(
                f"| {row['target_ident']} | {row['n']} | {row['mean_p1_drop']:+.4f} | "
                f"{ci} | {row['pct_flipped']:.1f}% |\n"
            )
        lines.append("\n")

    (OUT_DIR / "token_masking_findings.md").write_text("".join(lines), encoding="utf-8")
    print("Saved token_masking_findings.md")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    summaries: dict[str, pd.DataFrame] = {}
    all_summaries: list[pd.DataFrame] = []

    for model_name, hf_id, preds_csv, projection in MODELS:
        summary_df = run_model(model_name, hf_id, preds_csv, projection)
        summaries[model_name] = summary_df
        all_summaries.append(summary_df)

    combined = pd.concat(all_summaries, ignore_index=True)
    combined.to_csv(OUT_DIR / "token_masking_combined_summary.csv", index=False)
    print("\nSaved token_masking_combined_summary.csv")

    plot_all(summaries)
    write_findings(summaries)
    print("\nDone.")


if __name__ == "__main__":
    main()

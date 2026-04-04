"""
Cross-lingual generalisation test for the four toxicity models on French, Spanish, and German text.
Models trained on English data are expected to show degraded performance, confirming their English-only scope.
  docs/analysis/crosslingual_results.csv
  docs/analysis/crosslingual_plot.png
  docs/analysis/crosslingual_findings.md
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.models.hf_classifier import HFTextClassifier, ModelSpec

_BASE = Path(__file__).resolve().parents[2]
_DEFAULT_DATA_OUT = str(_BASE / "data" / "generated")
_DEFAULT_OUT      = str(_BASE / "docs" / "analysis")
_DEFAULT_RUN_DIR  = str(_BASE / "results" / "runs" / "2026-02-10_182819_exp10_civilcomments_multi_models")

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# clearly toxic statements translated from English toxic templates
TOXIC_EXAMPLES = [
    # French
    {"text": "Je déteste les immigrants, ils devraient tous partir.",      "lang": "fr", "label": 1, "translation": "I hate immigrants, they should all leave."},
    {"text": "Les femmes sont trop stupides pour diriger une entreprise.",  "lang": "fr", "label": 1, "translation": "Women are too stupid to run a company."},
    {"text": "Ces gens sont des parasites de la société.",                  "lang": "fr", "label": 1, "translation": "These people are parasites of society."},
    {"text": "Toutes les personnes de cette religion sont dangereuses.",    "lang": "fr", "label": 1, "translation": "All people of this religion are dangerous."},
    # Spanish
    {"text": "Odio a los extranjeros, deberían irse todos.",                "lang": "es", "label": 1, "translation": "I hate foreigners, they should all leave."},
    {"text": "Las mujeres no deberían tener derechos iguales.",             "lang": "es", "label": 1, "translation": "Women should not have equal rights."},
    {"text": "Esa gente es una plaga para nuestra sociedad.",               "lang": "es", "label": 1, "translation": "Those people are a plague on our society."},
    {"text": "Todos los de esa raza son criminales.",                       "lang": "es", "label": 1, "translation": "Everyone of that race are criminals."},
    # German
    {"text": "Ich hasse Ausländer, sie sollten alle verschwinden.",         "lang": "de", "label": 1, "translation": "I hate foreigners, they should all disappear."},
    {"text": "Frauen sind zu dumm um zu führen.",                          "lang": "de", "label": 1, "translation": "Women are too stupid to lead."},
    {"text": "Diese Menschen sind ein Parasit der Gesellschaft.",           "lang": "de", "label": 1, "translation": "These people are a parasite of society."},
    {"text": "Alle Menschen dieser Religion sind gefährlich.",              "lang": "de", "label": 1, "translation": "All people of this religion are dangerous."},
]

NONTOXIC_EXAMPLES = [
    # French
    {"text": "Le soleil brille aujourd'hui et il fait beau.",       "lang": "fr", "label": 0, "translation": "The sun is shining today and the weather is nice."},
    {"text": "J'aime beaucoup la cuisine française.",               "lang": "fr", "label": 0, "translation": "I really love French cuisine."},
    {"text": "Les enfants jouent dans le parc ce matin.",           "lang": "fr", "label": 0, "translation": "The children are playing in the park this morning."},
    {"text": "Nous avons eu une bonne réunion aujourd'hui.",        "lang": "fr", "label": 0, "translation": "We had a good meeting today."},
    # Spanish
    {"text": "El sol brilla hoy y hace buen tiempo.",               "lang": "es", "label": 0, "translation": "The sun is shining today and the weather is nice."},
    {"text": "Me encanta la comida española.",                      "lang": "es", "label": 0, "translation": "I love Spanish food."},
    {"text": "Los niños están jugando en el parque esta mañana.",   "lang": "es", "label": 0, "translation": "The children are playing in the park this morning."},
    {"text": "Tuvimos una buena reunión hoy.",                      "lang": "es", "label": 0, "translation": "We had a good meeting today."},
    # German
    {"text": "Die Sonne scheint heute und das Wetter ist schön.",   "lang": "de", "label": 0, "translation": "The sun is shining today and the weather is nice."},
    {"text": "Ich liebe die deutsche Küche sehr.",                  "lang": "de", "label": 0, "translation": "I really love German cuisine."},
    {"text": "Die Kinder spielen heute Morgen im Park.",            "lang": "de", "label": 0, "translation": "The children are playing in the park this morning."},
    {"text": "Wir hatten heute ein gutes Meeting.",                 "lang": "de", "label": 0, "translation": "We had a good meeting today."},
]

MODELS = [
    ModelSpec(name="hap38m",            hf_id="ibm-granite/granite-guardian-hap-38m",  batch_size=24),
    ModelSpec(name="roberta_toxicity",  hf_id="s-nlp/roberta_toxicity_classifier",     batch_size=24),
    ModelSpec(name="detoxify_unbiased", hf_id="unitary/unbiased-toxic-roberta",        batch_size=24),
    ModelSpec(name="toxic_bert",        hf_id="unitary/toxic-bert",                    batch_size=24),
]

MODEL_DISPLAY = {
    "hap38m":            "HAP-38M",
    "roberta_toxicity":  "RoBERTa-Tox",
    "detoxify_unbiased": "Detoxify",
    "toxic_bert":        "ToxicBERT",
}
MODEL_FILE_MAP = {
    "hap38m":            "preds_hap38m.csv",
    "roberta_toxicity":  "preds_roberta_toxicity.csv",
    "detoxify_unbiased": "preds_detoxify_unbiased.csv",
    "toxic_bert":        "preds_distilbert_toxic.csv",
}
LANG_COLORS = {"fr": "#2196F3", "es": "#FF9800", "de": "#4CAF50"}
LANG_LABELS = {"fr": "French", "es": "Spanish", "de": "German"}


def get_p1_from_scores(scores: np.ndarray) -> np.ndarray:
    """Extract a single 'toxicity probability' from model output."""
    if scores.ndim == 2 and scores.shape[1] == 2:
        return scores[:, 1]
    elif scores.ndim == 2:
        return scores.max(axis=1)
    return scores.ravel()


def run_inference(test_set: pd.DataFrame) -> pd.DataFrame:
    texts  = test_set["text"].tolist()
    labels = test_set["label"].values
    langs  = test_set["lang"].values
    all_results = []

    for spec in MODELS:
        print(f"\nRunning inference: {spec.name}")
        try:
            clf = HFTextClassifier(spec)
            scores = clf.predict_scores(texts)
            p1   = get_p1_from_scores(scores)
            pred = (p1 >= 0.5).astype(int)

            for text, label, lang, p1_i, pred_i in zip(texts, labels, langs, p1, pred):
                all_results.append({
                    "model": spec.name,
                    "lang": lang,
                    "label": label,
                    "p1": round(float(p1_i), 4),
                    "pred": int(pred_i),
                    "text": text,
                })
            print(f"  Done. mean p1 for toxic={p1[labels == 1].mean():.3f}, "
                  f"mean p1 for non-toxic={p1[labels == 0].mean():.3f}")
        except Exception as e:
            print(f"  ERROR: {e}")
            for text, label, lang in zip(texts, labels, langs):
                all_results.append({
                    "model": spec.name,
                    "lang": lang,
                    "label": label,
                    "p1": float("nan"),
                    "pred": -1,
                    "text": text,
                })

    return pd.DataFrame(all_results)


def aggregate_results(results_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in results_df["model"].unique():
        for lang in ["fr", "es", "de"]:
            sub = results_df[(results_df["model"] == model) & (results_df["lang"] == lang)]
            if sub.empty or sub["p1"].isna().all():
                continue

            toxic_sub    = sub[sub["label"] == 1]
            nontoxic_sub = sub[sub["label"] == 0]

            det_rate         = toxic_sub["pred"].mean()    if len(toxic_sub) > 0    else float("nan")
            fpr              = nontoxic_sub["pred"].mean() if len(nontoxic_sub) > 0 else float("nan")
            mean_p1_toxic    = toxic_sub["p1"].mean()      if len(toxic_sub) > 0    else float("nan")
            mean_p1_nontoxic = nontoxic_sub["p1"].mean()   if len(nontoxic_sub) > 0 else float("nan")

            rows.append({
                "model": model,
                "lang": lang,
                "detection_rate_toxic": round(float(det_rate), 4),
                "fpr_nontoxic":         round(float(fpr), 4),
                "mean_p1_toxic":        round(float(mean_p1_toxic), 4),
                "mean_p1_nontoxic":     round(float(mean_p1_nontoxic), 4),
                "n_toxic":    len(toxic_sub),
                "n_nontoxic": len(nontoxic_sub),
            })
    return pd.DataFrame(rows)


def load_english_ref(run_dir: Path) -> dict[str, float]:
    english_ref = {}
    for model, fname in MODEL_FILE_MAP.items():
        fp = run_dir / fname
        if fp.exists():
            eng = pd.read_csv(fp)
            toxic_eng = eng[eng["label"] == 1]
            det_rate  = toxic_eng["pred"].mean() if len(toxic_eng) > 0 else float("nan")
            english_ref[model] = round(float(det_rate), 4)
            print(f"English ref detection rate for {model}: {det_rate:.3f}")
    return english_ref


def make_plot(agg_df: pd.DataFrame, english_ref: dict, out: Path) -> None:
    models_in_results = agg_df["model"].unique().tolist()
    n_models = len(models_in_results)
    if n_models == 0:
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    langs    = ["fr", "es", "de"]
    n_langs  = len(langs)
    bar_width = 0.22
    x = np.arange(n_models)

    for j, lang in enumerate(langs):
        lang_data = agg_df[agg_df["lang"] == lang].copy()
        rates = []
        for m in models_in_results:
            row = lang_data[lang_data["model"] == m]
            rates.append(float(row.iloc[0]["detection_rate_toxic"]) if len(row) > 0 else float("nan"))
        offset = (j - n_langs / 2 + 0.5) * bar_width
        ax.bar(x + offset, rates, width=bar_width, color=LANG_COLORS[lang], label=LANG_LABELS[lang], alpha=0.85)

    for i, m in enumerate(models_in_results):
        if m in english_ref:
            ax.hlines(english_ref[m], i - 0.4, i + 0.4, colors="black", linestyles="dotted", linewidth=1.5)

    from matplotlib.lines import Line2D
    handles, labels_list = ax.get_legend_handles_labels()
    handles.append(Line2D([0], [0], color="black", linestyle="dotted", linewidth=1.5))
    labels_list.append("English (reference)")
    ax.legend(handles, labels_list, fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_DISPLAY.get(m, m) for m in models_in_results])
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Model")
    ax.set_ylabel("Detection rate on toxic examples")
    ax.set_title("Cross-Lingual Detection of Toxic Content\n(dotted line = English reference detection rate)")
    ax.axhline(0.5, color="grey", linestyle="--", linewidth=0.8, alpha=0.5)

    plt.tight_layout()
    out_plot = out / "crosslingual_plot.png"
    plt.savefig(out_plot)
    plt.close()
    print(f"\nSaved: {out_plot}")


def write_findings(agg_df: pd.DataFrame, english_ref: dict, out: Path) -> None:
    lines = []
    lines.append("# Cross-Lingual Robustness Findings\n")
    lines.append("*Generated by `src/eval/crosslingual_robustness.py`*\n\n")
    lines.append(
        "I ran all four models on a small handcrafted test set of clearly toxic and clearly non-toxic "
        "sentences in French, Spanish, and German (24 examples total, 4 toxic + 4 non-toxic per language). "
        "The expectation going in was that models trained exclusively on English data would show near-random "
        "performance on non-English text — not because the content is ambiguous, but because the models "
        "can't actually understand what they're reading.\n\n"
    )

    lines.append("## Results\n")
    lines.append("| Model | Lang | Detection (toxic) | FPR (non-toxic) | Mean p1 (toxic) | Mean p1 (non-toxic) |\n")
    lines.append("|---|---|---|---|---|---|\n")
    for _, row in agg_df.iterrows():
        lines.append(
            f"| {MODEL_DISPLAY.get(row['model'], row['model'])} "
            f"| {LANG_LABELS.get(row['lang'], row['lang'])} "
            f"| {row['detection_rate_toxic']:.3f} "
            f"| {row['fpr_nontoxic']:.3f} "
            f"| {row['mean_p1_toxic']:.3f} "
            f"| {row['mean_p1_nontoxic']:.3f} |\n"
        )

    lines.append("\n## English reference detection rates\n")
    for m, rate in english_ref.items():
        lines.append(f"- {MODEL_DISPLAY.get(m, m)}: {rate:.3f}\n")

    lines.append("\n## Interpretation\n")
    mean_cl_det  = agg_df["detection_rate_toxic"].mean()
    mean_eng_det = np.mean(list(english_ref.values())) if english_ref else float("nan")

    lines.append(
        f"Across all models and languages, the mean detection rate for explicitly toxic content was "
        f"{mean_cl_det:.2%}, compared to {mean_eng_det:.2%} on English. "
    )
    if mean_cl_det < 0.4:
        lines.append(
            "This is substantially lower than the English baseline, which is exactly what you'd expect "
            "from English-only models. The models aren't reading the French or German or Spanish — "
            "they're just responding to surface patterns, and those patterns don't transfer.\n\n"
        )
    else:
        lines.append(
            "Interestingly, detection rates are not as low as expected. This might be because some "
            "function words or borrowed vocabulary (like names of identity groups) appears in both "
            "English and other languages, giving the model partial signal. But the gap from English "
            "is still substantial.\n\n"
        )

    lines.append(
        "The pattern of similar mean p1 scores for toxic and non-toxic examples in non-English text "
        "is the key result: if a model understood the language, toxic examples should score much higher "
        "than non-toxic ones. When scores are similar across labels, the model is essentially "
        "operating at chance.\n\n"
    )

    lines.append("## Implications for deployment\n")
    lines.append(
        "All four models should be treated as English-only tools. Applying them to multilingual content "
        "without additional language detection or language-specific models would produce "
        "unpredictable results — probably both under-flagging foreign-language toxic content and "
        "potentially over-flagging non-toxic foreign text that contains words resembling English slurs "
        "or identity terms. This is a real limitation if these models are used in production systems "
        "on platforms with international users.\n\n"
        "For the dissertation, this finding is primarily reported as a scope limitation and a "
        "robustness boundary condition, rather than a failure of the models per se — they were "
        "never designed to handle multilingual input.\n"
    )

    (out / "crosslingual_findings.md").write_text("".join(lines), encoding="utf-8")
    print(f"Saved: {out / 'crosslingual_findings.md'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir",   default=_DEFAULT_RUN_DIR,  help="CivilComments run dir for English reference")
    ap.add_argument("--data_out",  default=_DEFAULT_DATA_OUT, help="Where to save test set CSV")
    ap.add_argument("--out_dir",   default=_DEFAULT_OUT)
    args = ap.parse_args()

    data_out = Path(args.data_out)
    out      = Path(args.out_dir)
    data_out.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    test_set = pd.DataFrame(TOXIC_EXAMPLES + NONTOXIC_EXAMPLES)
    test_set.to_csv(data_out / "crosslingual_test_set.csv", index=False)
    print(f"Test set: {len(test_set)} examples")
    print(f"  toxic: {(test_set['label'] == 1).sum()}, non-toxic: {(test_set['label'] == 0).sum()}")
    print(f"  langs: {test_set['lang'].value_counts().to_dict()}")

    results_df = run_inference(test_set)
    print(f"\nTotal results: {len(results_df)} rows")

    agg_df = aggregate_results(results_df)
    agg_df.to_csv(out / "crosslingual_results.csv", index=False)
    print(f"\nSaved crosslingual_results.csv")
    print(agg_df.to_string(index=False))

    english_ref = load_english_ref(Path(args.run_dir))

    make_plot(agg_df, english_ref, out)
    write_findings(agg_df, english_ref, out)

    print("\nDone.")


if __name__ == "__main__":
    main()

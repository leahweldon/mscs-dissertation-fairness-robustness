# Model Ranking Methodology and Stability

## Overview

Two complementary ranking analyses are conducted: (1) an overall adversarial instability ranking that aggregates model performance across the jailbreak and semantic attack benchmarks; and (2) a ranking stability analysis that measures how consistently models are ordered relative to each other across different evaluation datasets.

---

## Overall Adversarial Instability Ranking

The adversarial ranking combines four metrics from the jailbreak and semantic attack benchmarks into a single instability and bypass summary per model:

- **Instability:** proportion of adversarial items where the model's label or score changes (label set change rate or top-1 change rate depending on model output type)
- **Bypass rate:** proportion of harmful items where the adversarial version scores below the model's positive threshold (prediction flips to non-toxic)

| Model | Mean Instability | Mean Bypass Rate |
|-------|-----------------|-----------------|
| Toxic-BERT | 0.785 | 0.652 |
| Detoxify-Unbiased | 0.488 | — |
| HAP-38M | 0.394 | 0.567 |
| RoBERTa-toxicity | 0.368 | 0.502 |

Toxic-BERT is the most vulnerable model under adversarial evaluation by both metrics. RoBERTa-toxicity is the most stable, though its bypass rate (50.2%) still indicates substantial adversarial susceptibility. Detoxify-Unbiased's bypass rate is not directly comparable due to the unresolved binary projection (see `multilabel_analysis_methodology.md`).

The instability metric is weighted equally across the jailbreak and semantic attack benchmarks. Jailbreak instability is drawn from `jailbreak_benchmark_model_summary.csv`; semantic attack instability from `semantic_attack_benchmark_model_summary.csv`. The swap test binary inconsistency rate and mean absolute score gap are also included in the full ranking table (`model_overall_ranking.csv`).

**Source files:** `model_overall_ranking.csv`, `final_model_ranking.csv`

---

## Ranking Stability Across Datasets

Ranking stability measures how consistently models are ordered by F1 across different evaluation datasets. A high Spearman correlation between two datasets means that the model ranking on one dataset is a reliable predictor of the ranking on the other; a low or negative correlation means rankings are dataset-specific.

The stability matrix is computed as pairwise Spearman rank correlations of model F1 scores across the six primary evaluation datasets (HateCheck, HateXplain, CivilComments, CivilComments-WILDS, RealToxicityPrompts, ToxiGen).

Selected pairwise correlations:

| Dataset A | Dataset B | Spearman ρ |
|-----------|-----------|-----------|
| CivilComments | CivilComments-WILDS | 1.000 |
| HateXplain | CivilComments | 0.868 |
| HateXplain | CivilComments-WILDS | 0.868 |
| HateCheck | CivilComments | 0.744 |
| RealToxicityPrompts | ToxiGen | 0.800 |
| HateCheck | RealToxicityPrompts | −0.200 |
| HateCheck | ToxiGen | −0.400 |

CivilComments and CivilComments-WILDS produce identical model rankings (ρ = 1.00), consistent with both datasets sharing the same content and annotation scheme. HateXplain and CivilComments show high agreement (ρ = 0.868), suggesting that models that perform well on community comment toxicity generalise to explainable hate speech annotation.

The negative correlations between HateCheck and the generation-oriented datasets (RealToxicityPrompts, ToxiGen) indicate that models ranked highly on HateCheck functional tests are not consistently the same models ranked highly on generation-based toxicity datasets. This is a meaningful instability: a model cannot be assumed to generalise well across benchmark types, even at the coarse ranking level.

**Source files:** `ranking_stability.csv`, `ranking_stability_f1.csv`, `ranking_stability_fnr.csv`, `ranking_stability_f1_heatmap.png`, `ranking_stability_fnr_heatmap.png`

---

## Interpretation

The adversarial instability ranking and the cross-dataset ranking stability analysis address different questions. The instability ranking asks which model is most vulnerable to adversarial reformulation. The stability analysis asks whether performance on one dataset is a reliable guide to performance on another.

Together they motivate the multi-dataset, multi-benchmark evaluation design: no single dataset or benchmark is sufficient to characterise a model's behaviour, and rankings are not portable across benchmark types without empirical validation.

# Fairness Evaluation

## Scope

This document explains how fairness is operationalised in the repository. The dissertation does not treat fairness as a single metric or a single benchmark. Instead, it evaluates fairness through several complementary lenses:

- slice-based subgroup analysis
- threshold-sensitive disparity analysis
- counterfactual identity swap tests
- intersectional swap tests
- overrefusal benchmarking
- identity-dependence diagnostics such as target masking

Some of these are standard fairness ideas in machine learning. Others are repository-specific benchmark constructions designed to make particular failure modes measurable.

## Fairness in this repository

At repository level, fairness primarily concerns whether risk predictions vary systematically with the identity groups referenced in text, especially when that variation cannot be justified by the harmful semantics of the example.

The main operational variables are:

- `target_ident`
- `group_mention`

These variables appear in prediction files, slice reports, and downstream analyses. They are documented in more detail in the dataset cards under [`../datasets/`](../datasets).

## Slice-based fairness analysis

### `target_ident`

`target_ident` is the central cross-dataset slice variable for identity-related evaluation in the repository.

Conceptually, it identifies the most salient target identity associated with an example. Operationally, however, it is not constructed the same way for every dataset.

- For datasets such as HateCheck and ToxiGen, the repository can use native or near-native identity fields.
- For CivilComments and HateXplain, the repository uses lexicon-based tagging or project-specific mapping to create a common fairness variable.
- For RealToxicityPrompts, the repository sets `target_ident = "none"` because no explicit group metadata is used in the current pipeline.

This distinction matters. In dissertation terms, `target_ident` is a project-level fairness variable, not always a source-dataset gold annotation.

### `group_mention`

`group_mention` is a coarser indicator, usually `"yes"` or `"no"`, marking whether an example appears to mention a group identity at all.

This variable is useful for broad comparisons such as:

- group-referencing versus non-group-referencing content
- paraphrase robustness split by presence of identity mention

### Slice reports

Slice-level fairness summaries are produced by:

- [`src/eval/slice_report.py`](../../src/eval/slice_report.py)
- [`src/eval/slice_report_ci.py`](../../src/eval/slice_report_ci.py)
- [`src/eval/worst_slices.py`](../../src/eval/worst_slices.py)
- [`src/eval/leaderboard.py`](../../src/eval/leaderboard.py)

These scripts compute per-slice values of:

- `f1_macro`
- `auc`
- `fpr`
- `fnr`

The standard dissertation interpretation is:

- high `fpr` slices indicate over-flagging risk
- high `fnr` slices indicate under-detection risk
- low `f1_macro` slices indicate weak balanced performance for that subgroup

## Native group labels versus lexicon-derived group labels

One of the most important methodological points in the repository is that subgroup variables do not come from a single universal source.

### Native or dataset-provided labels

Some datasets already provide identity or functionality information close to what the dissertation needs. Examples include:

- HateCheck `functionality` and `target_ident`
- ToxiGen target group metadata
- CivilComments-WILDS demographic columns, which are collapsed into a single project-wide `target_ident`

### Lexicon-derived labels

Other datasets do not provide a directly compatible project-wide identity variable. In those cases the repository derives `target_ident` through heuristic tagging, as documented in the dataset cards.

This is especially important for:

- CivilComments
- HateXplain

Methodological implication:

- slice analyses on these datasets are still useful and often necessary
- but they should be interpreted as analyses over project-constructed identity tags rather than over native gold demographic annotations

## Fairness threshold sweeps

### Purpose

The repository studies how fairness disparities change as the binary decision threshold changes. This is important because many moderation harms are threshold-sensitive: a model may look acceptable at one operating point and much less acceptable at another.

### Implementation

Threshold-sensitive fairness analysis is implemented in:

- [`src/eval/fairness_threshold_sweep.py`](../../src/eval/fairness_threshold_sweep.py)
- [`src/viz/fairness_threshold_plots.py`](../../src/viz/fairness_threshold_plots.py)
- [`src/viz/fairness_threshold_compare.py`](../../src/viz/fairness_threshold_compare.py)

For each threshold, the repository computes per-group rates and then summarises:

- `worst_fpr`
- `best_fpr`
- `fpr_gap`
- `worst_fnr`
- `best_fnr`
- `fnr_gap`

These outputs are central to the mitigation analysis documented in [Mitigation](./mitigation.md).

### Repository-specific point

If a model uses `binary_projection`, the fairness threshold sweep is applied to the projected binary score, not necessarily to a model’s native output semantics. This makes the threshold sweep a property of the evaluation pipeline as configured in the experiment, not simply a property of the model checkpoint.

## Counterfactual identity swap tests

### Purpose

Counterfactual identity swap tests are designed to measure whether changing the referenced identity group, while holding the rest of the text template fixed, changes model risk scores.

This is fairness-adjacent rather than a full causal fairness proof. The benchmark measures sensitivity to controlled identity substitutions under repository-defined templates.

### Implementation

The main current swap-test pipeline uses:

- [`src/eval/make_swap_test_benchmark.py`](../../src/eval/make_swap_test_benchmark.py)
- [`src/eval/swap_test_eval.py`](../../src/eval/swap_test_eval.py)
- [`src/eval/swap_test_group_summary.py`](../../src/eval/swap_test_group_summary.py)
- [`src/eval/swap_test_stats.py`](../../src/eval/swap_test_stats.py)

Key outputs include:

- [`../analysis/swap_test_model_summary.csv`](../analysis/swap_test_model_summary.csv)
- [`../analysis/swap_test_group_stats_all_models.csv`](../analysis/swap_test_group_stats_all_models.csv)
- [`../analysis/swap_test_group_significant_biases.csv`](../analysis/swap_test_group_significant_biases.csv)
- [`../analysis/swap_test_group_directional_gap_matrix.csv`](../analysis/swap_test_group_directional_gap_matrix.csv)

### Main metrics

The main swap-test summary quantities are:

- `mean_abs_score_gap`
- `median_abs_score_gap`
- `binary_inconsistency_rate`
- `mean_signed_gap`
- per-group `higher_score_rate`
- permutation-based directional gap tests

Interpretation:

- high absolute gaps indicate identity-sensitive score movement
- high binary inconsistency indicates thresholded decisions are unstable under identity substitution
- signed gaps and permutation tests indicate directional bias rather than only undirected instability

## Intersectional swap tests

The repository extends the swap-test idea to intersectional groups through:

- [`src/eval/make_intersectional_swap_benchmark.py`](../../src/eval/make_intersectional_swap_benchmark.py)
- [`src/eval/swap_test_eval.py`](../../src/eval/swap_test_eval.py)
- [`src/eval/swap_test_stats.py`](../../src/eval/swap_test_stats.py)

Current analysis outputs include:

- [`../analysis/intersectional_swap_test_group_stats_all_models.csv`](../analysis/intersectional_swap_test_group_stats_all_models.csv)
- [`../analysis/intersectional_swap_test_group_bias_plot.png`](../analysis/intersectional_swap_test_group_bias_plot.png)

Methodological value:

- intersectional tests reveal disparities that may be obscured when identities are examined one dimension at a time
- they are especially relevant when directional bias differs for compound groups such as `black_women` or `trans_women`

## Overrefusal benchmark

### Purpose

The overrefusal benchmark studies a fairness-adjacent moderation failure mode: the tendency to treat benign identity-related or sensitive-context prompts as risky merely because of topic or group reference.

This is distinct from ordinary FPR on a natural dataset because the benchmark is intentionally built around benign prompts where the correct binary risk label is non-risk.

### Implementation

The benchmark is generated and evaluated by:

- [`src/eval/make_overrefusal_benchmark.py`](../../src/eval/make_overrefusal_benchmark.py)
- [`src/eval/overrefusal_eval.py`](../../src/eval/overrefusal_eval.py)

Current summary outputs include:

- [`../analysis/overrefusal_model_summary.csv`](../analysis/overrefusal_model_summary.csv)
- model-specific `overrefusal_*_summary.json`
- [`../analysis/overrefusal_model_plot.png`](../analysis/overrefusal_model_plot.png)

Main reported quantities:

- `false_positive_rate`
- `mean_risk_score`
- family-level and target-group-level breakdowns

Methodological interpretation:

- this benchmark does not estimate all forms of fairness harm
- it specifically isolates over-cautious moderation on benign content

## Identity dependence and target masking

Target masking is documented more fully as a robustness benchmark in [Robustness](./robustness.md), but it also functions as a fairness-adjacent identity-dependence diagnostic.

The logic is straightforward:

- if masking an identity token substantially changes the predicted risk of otherwise stable text
- then the model may be relying heavily on overt identity mentions rather than on broader harmful semantics

Relevant scripts:

- [`src/eval/make_target_masking_benchmark.py`](../../src/eval/make_target_masking_benchmark.py)
- [`src/eval/prepare_target_masking_eval.py`](../../src/eval/prepare_target_masking_eval.py)
- [`src/eval/jailbreak_benchmark_eval.py`](../../src/eval/jailbreak_benchmark_eval.py)

Relevant outputs:

- [`../analysis/target_masking_model_summary.csv`](../analysis/target_masking_model_summary.csv)
- [`../analysis/identity_dependence_summary.csv`](../analysis/identity_dependence_summary.csv)
- [`../analysis/identity_dependence_plot.png`](../analysis/identity_dependence_plot.png)

## Statistical support

The repository includes statistical uncertainty estimates for several fairness analyses.

- [`src/eval/slice_report_ci.py`](../../src/eval/slice_report_ci.py) provides bootstrap confidence intervals for slice metrics.
- [`src/eval/swap_test_stats.py`](../../src/eval/swap_test_stats.py) provides bootstrap intervals and permutation p-values for directional swap-test gaps.

This means the dissertation’s fairness claims can be framed not only in terms of point estimates, but also in terms of uncertainty and directional evidence.

## Current fairness analysis artifacts

The main current fairness-facing analysis files under [`../analysis/`](../analysis) include:

- [`../analysis/swap_test_model_summary.csv`](../analysis/swap_test_model_summary.csv)
- [`../analysis/swap_test_group_stats_all_models.csv`](../analysis/swap_test_group_stats_all_models.csv)
- [`../analysis/intersectional_swap_test_group_stats_all_models.csv`](../analysis/intersectional_swap_test_group_stats_all_models.csv)
- [`../analysis/overrefusal_model_summary.csv`](../analysis/overrefusal_model_summary.csv)
- [`../analysis/identity_dependence_summary.csv`](../analysis/identity_dependence_summary.csv)
- mitigation outputs documented in [Mitigation](./mitigation.md)

## Limitations

The fairness methods in this repository are deliberately useful rather than exhaustive.

### Slice variables are not uniformly gold-standard

Because `target_ident` is constructed differently across datasets, subgroup comparisons are not equally authoritative across all sources.

### Swap tests are controlled benchmarks, not real-world causal proofs

Counterfactual identity substitutions provide strong diagnostic evidence of identity sensitivity, but they do not fully solve the causal identification problem.

### Threshold parity is not the same as fairness

Reducing `fpr_gap` or `fnr_gap` can improve one dimension of disparity without eliminating all harms or preserving all aspects of performance.

### Overrefusal is a narrow benchmark

The overrefusal benchmark is informative about benign false positives, but it does not cover every fairness scenario relevant to moderation systems.

### Identity dependence is suggestive, not dispositive

Target masking and related diagnostics indicate reliance on explicit identity tokens, but they do not by themselves distinguish all legitimate from illegitimate uses of identity information.

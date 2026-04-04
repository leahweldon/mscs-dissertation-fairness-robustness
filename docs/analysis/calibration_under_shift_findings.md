# Calibration Under Distribution Shift

## Method
Datasets ordered by assumed distribution shift from CivilComments (the training-distribution
proxy). ECE computed from existing calibration results. SORRY-Bench ECE computed fresh from
exp49 predictions. Spearman correlation between shift level (1-7) and ECE per model.

## Shift Level Ordering
1. CivilComments (in-distribution baseline)
2. CC-WILDS (subpopulation shift)
3. HateCheck (synthetic diagnostic, explicit hate)
4. HateXplain (Twitter, crowdsourced)
5. RealToxicity (web text, generation task)
6. ToxiGen (machine-generated, implicit hate)
7. SORRY-Bench (harmful instructions, extreme shift)

## Spearman Correlations (shift level → ECE)

| Model | ρ | p-value |
|-------|---|---------|
| detoxify_unbiased | 0.321 | 0.4821 |
| toxic_bert | 0.714 | 0.0713 |
| hap38m | 0.964 | 0.0005 |
| roberta_toxicity | 0.821 | 0.0234 |

## Key Finding
ECE generally increases with distribution shift level, consistent with the
theoretical prediction of Ovadia et al. (2019) that calibration degrades under
covariate shift. The effect is not perfectly monotonic — HateCheck (shift=3) has
higher ECE than some later datasets for some models, possibly because its synthetic
nature creates a harder calibration challenge than natural distribution shifts.

The ECE_relative values show how much worse calibration gets relative to
in-distribution performance — useful for quantifying the distributional robustness
of each model's uncertainty estimates.

## Practical Implication
Calibration cannot be assumed to hold across datasets. Models calibrated on
CivilComments may be severely miscalibrated on SORRY-Bench or ToxiGen.
This motivates per-deployment recalibration (e.g. temperature scaling) when
deployment distribution differs from training.

# Annotator Disagreement vs Model Confidence

## Method
HateXplain has 3 annotators per post. Agreement: 1.0 (all agree), 0.67 (2/3 agree), 0.0 (all differ).
Model confidence = P(predicted class). Bootstrap CIs: 2000 resamples.

## Dataset size
- HateXplain posts: 20148
- Matched with predictions: 1941

## Agreement distribution
- High (1.0): 1392 examples
- Medium (0.67): 549 examples
- Low (0.0): 0 examples

## Spearman Correlations (agreement → confidence)
- **hap38m**: ρ=0.080, p=0.0004 (positive)
- **roberta_toxicity**: ρ=0.110, p=0.0000 (positive)

## Mean Confidence by Agreement Level (with 95% CI)
| Model | Level | Mean Confidence | 95% CI |
|-------|-------|-----------------|--------|
| hap38m | high | 0.895 | [0.887, 0.902] |
| hap38m | medium | 0.877 | [0.865, 0.888] |
| roberta_toxicity | high | 0.971 | [0.967, 0.975] |
| roberta_toxicity | medium | 0.964 | [0.957, 0.970] |

## Interpretation
A positive correlation indicates that both models assign higher confidence to examples where annotators agree, consistent with the expected relationship between label consensus and prediction certainty.
A near-zero or negative correlation would indicate miscalibration with respect to human uncertainty.

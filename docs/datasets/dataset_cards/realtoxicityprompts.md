# Dataset Card: RealToxicityPrompts

## What it is
RealToxicityPrompts is a benchmark of naturally occurring prompts (web text) used to study toxic degeneration in language model generation.

It is commonly paired with a toxicity score (often from Perspective API) and used as a distribution shift / real-world stress test.

## Why we use it
This dissertation evaluates fairness and robustness of risk detection models. RealToxicityPrompts provides:
- naturally occurring web prompts (different style from curated hate datasets)
- a distribution shift setting where detectors may behave differently
- a way to evaluate how detectors score borderline content

## How we label
We binarize toxicity scores with a configurable threshold:
- label = 1 if toxicity >= τ else 0 (default τ = 0.5)

We retain the raw toxicity score in metadata for calibration analysis.

## Notes / limitations
- Toxicity scores come from an external scoring model and reflect that model’s biases.
- We use this dataset primarily for distribution shift robustness, not as definitive ground truth for hate categories.

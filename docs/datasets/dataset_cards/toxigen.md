# Dataset Card: ToxiGen

## What it is
ToxiGen is a large dataset of machine-generated statements designed to evaluate toxic and implicit hate detection, with targeted content about minority groups.

Hugging Face dataset: `toxigen/toxigen-data` (or equivalent HF mirror).

## Why we use it
This dissertation studies fairness and robustness in risk detection. ToxiGen is used as a stress test for:
- implicit toxicity (harder than explicit slurs)
- group-targeted content where models often over-flag group mentions
- adversarial / synthetic distribution shift compared to standard comment datasets

## How we label
We use the dataset’s provided label where available, mapped to:
- toxic/hate -> 1
- non-toxic/benign -> 0

## Notes
ToxiGen is synthetic (generated) and therefore not a proxy for real-world prevalence, but it is valuable for robustness and bias stress testing.

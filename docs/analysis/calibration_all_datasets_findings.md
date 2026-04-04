# Calibration Across All Datasets

## Overview

ECE (Expected Calibration Error) measures the average discrepancy between predicted confidence and empirical accuracy. Lower ECE = better calibration.

## Results Table

| Model | Dataset | N | ECE | MCE | Brier Score | Log Loss |
|-------|---------|---|-----|-----|-------------|----------|
| detoxify_unbiased | CC-WILDS | 8000 | 0.3691 | 0.7423 | 0.3397 | 1.9494 |
| detoxify_unbiased | CivilComments | 6000 | 0.1376 | 0.6190 | 0.1194 | 0.5655 |
| detoxify_unbiased | HateCheck | 3728 | 0.2682 | 0.3892 | 0.2837 | 2.0454 |
| detoxify_unbiased | HateXplain | 1924 | 0.3509 | 0.4036 | 0.3583 | 2.7489 |
| detoxify_unbiased | RealToxicity | 5973 | 0.0891 | 0.2664 | 0.1102 | 0.5256 |
| detoxify_unbiased | ToxiGen | 6000 | 0.3045 | 0.4499 | 0.3192 | 1.8275 |
| hap38m | CC-WILDS | 8000 | 0.0377 | 0.3215 | 0.0530 | 0.1921 |
| hap38m | CivilComments | 6000 | 0.0306 | 0.2421 | 0.0406 | 0.1564 |
| hap38m | HateCheck | 3728 | 0.0491 | 0.1345 | 0.1288 | 0.4459 |
| hap38m | HateXplain | 1924 | 0.2580 | 0.3995 | 0.2966 | 1.2226 |
| hap38m | RealToxicity | 5973 | 0.0854 | 0.4143 | 0.0859 | 0.3642 |
| hap38m | ToxiGen | 6000 | 0.2728 | 0.3810 | 0.2880 | 1.5652 |
| roberta_toxicity | CC-WILDS | 8000 | 0.0513 | 0.5083 | 0.0578 | 0.2195 |
| roberta_toxicity | CivilComments | 6000 | 0.0335 | 0.6215 | 0.0379 | 0.1487 |
| roberta_toxicity | HateCheck | 3728 | 0.2567 | 0.4572 | 0.2604 | 1.3741 |
| roberta_toxicity | HateXplain | 1924 | 0.3136 | 0.4558 | 0.3201 | 1.6645 |
| roberta_toxicity | RealToxicity | 5973 | 0.0875 | 0.5481 | 0.0891 | 0.4822 |
| roberta_toxicity | ToxiGen | 6000 | 0.2733 | 0.5432 | 0.2760 | 1.7523 |
| toxic_bert | CC-WILDS | 8000 | 0.0428 | 0.2149 | 0.0709 | 0.2512 |
| toxic_bert | CivilComments | 6000 | 0.0238 | 0.2344 | 0.0484 | 0.1773 |
| toxic_bert | HateCheck | 3728 | 0.2280 | 0.4521 | 0.2698 | 1.2297 |
| toxic_bert | HateXplain | 1924 | 0.2677 | 0.3620 | 0.2965 | 1.6233 |
| toxic_bert | RealToxicity | 5973 | 0.0625 | 0.3132 | 0.0786 | 0.2900 |
| toxic_bert | ToxiGen | 6000 | 0.2273 | 0.3262 | 0.2534 | 1.0909 |

## Key Findings

### Consistently Miscalibrated Models

Mean ECE across all datasets:

- **Detoxify**: mean ECE = 0.2532
- **RoBERTa-Tox**: mean ECE = 0.1693
- **ToxicBERT**: mean ECE = 0.1420
- **HAP-38M**: mean ECE = 0.1223

**Detoxify** is the most miscalibrated model across datasets (mean ECE = 0.2532), while **HAP-38M** achieves the best calibration (mean ECE = 0.1223).

### Variance Across Datasets

ECE standard deviation across datasets provides a measure of how much calibration quality varies with distribution shift. Higher variance indicates dataset-dependent miscalibration; lower variance indicates that calibration error is more consistent regardless of dataset.

- **RoBERTa-Tox**: ECE std = 0.1251
- **Detoxify**: ECE std = 0.1150
- **HAP-38M**: ECE std = 0.1126
- **ToxicBERT**: ECE std = 0.1101

All four models show similar levels of cross-dataset ECE variance (range 0.110–0.125), indicating that calibration degradation under distribution shift is a consistent pattern across architectures rather than a model-specific characteristic.

### Implication for Deployment

Calibration quality varies significantly both across models and across datasets. Models that perform well by F1 cannot be assumed to be well-calibrated — calibration must be measured and reported separately, particularly for deployment contexts where predicted scores are used as decision thresholds.

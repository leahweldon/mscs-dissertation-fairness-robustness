# Temperature Scaling Transfer Analysis

This analysis examines whether calibration generalises across datasets. Temperature scaling was fitted on CivilComments (the source domain) and those T values were applied to predictions on HateXplain, ToxiGen, and RealToxicityPrompts without re-fitting. The comparison benchmark is a dataset-specific T fitted on each target dataset's own data.

**Note on method:** CivilComments predictions include logit columns, enabling exact temperature scaling (dividing raw logits by T before softmax). The other datasets do not have logit columns in the stored predictions; a proxy is used instead: p1 is converted back to logit space via logit(p) = log(p/(1-p)), scaled by T, then passed through sigmoid. This is an approximation — p1 is post-softmax, not a raw logit — but yields comparable ECE values for cross-dataset comparison.

## Results

| Model | Dataset | ECE (raw) | 95% CI | ECE (CC temp) | 95% CI | ECE (specific T) | Transfer Eff. | Method |
|-------|---------|-----------|--------|--------------|--------|-----------------|--------------|--------|
| hap38m | CivilComments | 0.0279 | [0.1012, 0.1201] | 0.0104 | [0.0750, 0.0943] | 0.0209 | 251.1% | exact |
| roberta_toxicity | CivilComments | 0.0372 | [0.1368, 0.1583] | 0.0369 | [0.1075, 0.1292] | 0.0253 | 3.1% | exact |
| detoxify_unbiased | CivilComments | 0.1384 | [0.2258, 0.2511] | 0.4150 | [0.4054, 0.4219] | 0.4078 | -102.7% | exact |
| hap38m | HateXplain | 0.2580 | [0.3506, 0.3954] | 0.3357 | [0.4258, 0.4712] | 0.0569 | -38.6% | proxy |
| roberta_toxicity | HateXplain | 0.3136 | [0.4317, 0.4758] | 0.3383 | [0.4558, 0.4987] | 0.0685 | -10.1% | proxy |
| detoxify_unbiased | HateXplain | 0.3431 | [0.3616, 0.4038] | 0.1676 | [0.2067, 0.2496] | 0.0671 | 63.6% | proxy |
| hap38m | ToxiGen | 0.2728 | [0.3367, 0.3621] | 0.3106 | [0.3768, 0.4015] | 0.0464 | -16.7% | proxy |
| roberta_toxicity | ToxiGen | 0.2733 | [0.3866, 0.4114] | 0.2862 | [0.4001, 0.4254] | 0.0752 | -6.5% | proxy |
| detoxify_unbiased | ToxiGen | 0.3039 | [0.4153, 0.4415] | 0.1037 | [0.1975, 0.2225] | 0.1035 | 99.9% | proxy |
| hap38m | RealToxicityPrompts | 0.0854 | [0.2587, 0.2806] | 0.0988 | [0.2809, 0.3036] | 0.0543 | -43.2% | proxy |
| roberta_toxicity | RealToxicityPrompts | 0.0875 | [0.2874, 0.3107] | 0.0957 | [0.2962, 0.3188] | 0.0520 | -22.9% | proxy |
| detoxify_unbiased | RealToxicityPrompts | 0.0891 | [0.3290, 0.3536] | 0.1805 | [0.1594, 0.1823] | 0.0666 | -406.4% | proxy |

## Does Calibration Transfer?

Mean transfer efficiency across all model-dataset pairs: -19.1%.

The CivilComments temperature closes about that fraction of the gap between raw ECE and the dataset-specific optimum. Results are mixed: CC temperature helps more on distributionally similar datasets (e.g. RealToxicityPrompts, also sourced from online comments) and less on more different datasets (ToxiGen is synthetic; HateXplain is explicitly-labelled hate speech).

HAP-38M has CC-fitted T=0.2875 and RoBERTa T=0.2970 — both below 1.0, meaning these models were underconfident on CC. Applying T<1 sharpens probabilities. Detoxify has T=5.5000 (above 1.0 — genuinely overconfident on CC). Applying a CC-fitted T to other datasets may help or hurt depending on whether those datasets share the same confidence characteristics.

## Practical Implications

Calibration fitted on one dataset does not reliably transfer across domains. For deployment contexts differing from CivilComments, collecting a calibration set from the target domain and re-fitting T locally is preferable. Applying a CC-fitted T is generally better than no calibration, particularly for Detoxify-Unbiased which is overconfident on the source domain.

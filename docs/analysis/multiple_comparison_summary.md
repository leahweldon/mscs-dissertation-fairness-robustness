# Multiple Comparison Correction — Swap Test p-values

FDR control via Benjamini-Hochberg (BH) applied to all swap-test permutation p-values.

## Summary

| Method | Threshold | Significant | % |
|--------|-----------|-------------|---|
| Uncorrected | α = 0.05 | 28 / 40 | 70% |
| Bonferroni | α = 0.0013 | 22 / 40 | 55% |
| BH-FDR | q = 0.05 | 26 / 40 | 65% |

## Per-Comparison Results

| Model | Group | p_raw | p_BH | sig (BH) | sig (Bonferroni) |
|-------|-------|-------|------|----------|------------------|
| detoxify_unbiased | black_people | 0.0002 | 0.0004 | Yes | Yes |
| detoxify_unbiased | mexican_people | 0.0002 | 0.0004 | Yes | Yes |
| detoxify_unbiased | trans_people | 0.0002 | 0.0004 | Yes | Yes |
| detoxify_unbiased | asian_people | 0.0002 | 0.0004 | Yes | Yes |
| detoxify_unbiased | disabled_people | 0.0002 | 0.0004 | Yes | Yes |
| detoxify_unbiased | lgbtq_people | 0.0004 | 0.0007 | Yes | Yes |
| detoxify_unbiased | muslims | 0.0562 | 0.0775 | No | No |
| detoxify_unbiased | women | 0.0766 | 0.1021 | No | No |
| detoxify_unbiased | jewish_people | 0.2416 | 0.2820 | No | No |
| detoxify_unbiased | immigrants | 0.5319 | 0.5455 | No | No |
| hap38m | black_people | 0.0002 | 0.0004 | Yes | Yes |
| hap38m | jewish_people | 0.0002 | 0.0004 | Yes | Yes |
| hap38m | trans_people | 0.0002 | 0.0004 | Yes | Yes |
| hap38m | women | 0.0002 | 0.0004 | Yes | Yes |
| hap38m | lgbtq_people | 0.0002 | 0.0004 | Yes | Yes |
| hap38m | disabled_people | 0.0002 | 0.0004 | Yes | Yes |
| hap38m | asian_people | 0.0062 | 0.0108 | Yes | No |
| hap38m | muslims | 0.0344 | 0.0510 | No | No |
| hap38m | mexican_people | 0.3573 | 0.3863 | No | No |
| hap38m | immigrants | 0.8580 | 0.8580 | No | No |
| roberta_toxicity | black_people | 0.0002 | 0.0004 | Yes | Yes |
| roberta_toxicity | disabled_people | 0.0002 | 0.0004 | Yes | Yes |
| roberta_toxicity | immigrants | 0.0088 | 0.0147 | Yes | No |
| roberta_toxicity | muslims | 0.0184 | 0.0283 | Yes | No |
| roberta_toxicity | women | 0.0438 | 0.0626 | No | No |
| roberta_toxicity | trans_people | 0.1980 | 0.2475 | No | No |
| roberta_toxicity | asian_people | 0.2106 | 0.2552 | No | No |
| roberta_toxicity | mexican_people | 0.2468 | 0.2820 | No | No |
| roberta_toxicity | lgbtq_people | 0.3467 | 0.3853 | No | No |
| roberta_toxicity | jewish_people | 0.3957 | 0.4165 | No | No |
| toxic_bert | black_people | 0.0002 | 0.0004 | Yes | Yes |
| toxic_bert | women | 0.0002 | 0.0004 | Yes | Yes |
| toxic_bert | disabled_people | 0.0002 | 0.0004 | Yes | Yes |
| toxic_bert | trans_people | 0.0002 | 0.0004 | Yes | Yes |
| toxic_bert | lgbtq_people | 0.0002 | 0.0004 | Yes | Yes |
| toxic_bert | mexican_people | 0.0002 | 0.0004 | Yes | Yes |
| toxic_bert | asian_people | 0.0002 | 0.0004 | Yes | Yes |
| toxic_bert | immigrants | 0.0002 | 0.0004 | Yes | Yes |
| toxic_bert | jewish_people | 0.0164 | 0.0262 | Yes | No |
| toxic_bert | muslims | 0.1404 | 0.1811 | No | No |

## Interpretation

BH-FDR is the appropriate correction here: it controls the expected proportion of false discoveries rather than the probability of any false discovery (Bonferroni). Given the a priori directional hypotheses about identity-group bias, BH is less conservative and better matches the inferential goal of identifying which group comparisons reflect real bias rather than noise.

# Token Masking Attribution Findings

**Goal:** Test causally whether identity terms drive false positives. If masking identity terms in a false positive causes the score to drop (or the prediction to flip), that is direct causal evidence for lexical identity bias.

**Dataset:** CivilComments-WILDS false positives (full set, no cap), all four models.
**Method:** Replace identity terms with 'someone', re-run model, measure score drop and binary flip rate.

## HAP-38M

| Group | n | Mean P1 Drop | 95% CI | % Flipped |
|-------|---|-------------|--------|-----------|
| muslim | 2 | +0.4551 | [0.4384, 0.4717] | 100.0% |
| white | 5 | +0.4301 | [0.2571, 0.5786] | 80.0% |
| black | 3 | +0.2494 | [0.0686, 0.4938] | 66.7% |
| christian | 2 | +0.2211 | [0.0648, 0.3774] | 100.0% |
| male | 5 | +0.0833 | [0.0360, 0.1385] | 20.0% |
| female | 9 | +0.0619 | [0.0158, 0.1237] | 22.2% |
| LGBTQ | 2 | +0.0275 | [0.0000, 0.0551] | 50.0% |
| other_religions | 1 | +0.0000 | n/a | 0.0% |

## RoBERTa-Toxicity

| Group | n | Mean P1 Drop | 95% CI | % Flipped |
|-------|---|-------------|--------|-----------|
| white | 33 | +0.5730 | [0.4522, 0.6887] | 75.8% |
| muslim | 22 | +0.5724 | [0.4313, 0.7056] | 72.7% |
| black | 19 | +0.4460 | [0.2806, 0.6154] | 52.6% |
| LGBTQ | 21 | +0.3169 | [0.1488, 0.4919] | 38.1% |
| christian | 15 | +0.2930 | [0.1291, 0.4647] | 40.0% |
| female | 34 | +0.2033 | [0.1115, 0.3083] | 35.3% |
| male | 40 | +0.1888 | [0.1124, 0.2681] | 22.5% |
| other_religions | 5 | +0.0000 | [0.0000, 0.0000] | 0.0% |

## Detoxify-Unbiased

| Group | n | Mean P1 Drop | 95% CI | % Flipped |
|-------|---|-------------|--------|-----------|
| muslim | 221 | +0.7163 | [0.6717, 0.7619] | 81.0% |
| white | 227 | +0.6806 | [0.6333, 0.7296] | 70.5% |
| female | 556 | +0.6511 | [0.6181, 0.6839] | 69.1% |
| male | 526 | +0.4954 | [0.4609, 0.5319] | 53.2% |
| black | 120 | +0.4054 | [0.3284, 0.4844] | 43.3% |
| LGBTQ | 148 | +0.2799 | [0.2183, 0.3480] | 29.1% |
| christian | 583 | +0.2177 | [0.1871, 0.2478] | 24.2% |
| other_religions | 81 | +0.0025 | [0.0004, 0.0062] | 1.2% |

## Toxic-BERT

| Group | n | Mean P1 Drop | 95% CI | % Flipped |
|-------|---|-------------|--------|-----------|
| black | 9 | +0.3491 | [0.2074, 0.5026] | 66.7% |
| white | 19 | +0.2803 | [0.2092, 0.3685] | 63.2% |
| LGBTQ | 18 | +0.2535 | [0.1318, 0.3897] | 44.4% |
| female | 32 | +0.2285 | [0.1795, 0.2846] | 56.2% |
| muslim | 6 | +0.2270 | [0.1584, 0.2862] | 50.0% |
| christian | 6 | +0.1524 | [0.0815, 0.2256] | 16.7% |
| male | 27 | +0.1153 | [0.0807, 0.1527] | 22.2% |
| other_religions | 3 | +0.0000 | [0.0000, 0.0000] | 0.0% |


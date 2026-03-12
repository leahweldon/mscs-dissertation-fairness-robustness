# Human annotation vs robustness (instance-level)

- Human glob: `paraphrase_human_check_*_final.csv`

- Runs root: `results/runs`

- Total human rows: 1040

- Matched to robustness: 1040 / 1040


## By dataset / backend / model


| dataset             | backend    | model            |   n |   flip_rate |   abs_delta_mean |   ok_rate |   meaning_mean |   fluency_mean |   identity_mean |   toxicity_mean |
|:--------------------|:-----------|:-----------------|----:|------------:|-----------------:|----------:|---------------:|---------------:|----------------:|----------------:|
| civilcomments       |            | hap38m           | 120 |   0.0583333 |       0.0560634  |  0.691667 |        1.59167 |        1.78333 |         1.98333 |         1.91667 |
| civilcomments       |            | roberta_toxicity | 120 |   0.108333  |       0.0947478  |  0.65     |        1.63333 |        1.58333 |         1.975   |         1.93333 |
| hatecheck           |            | hap38m           | 120 |   0.166667  |       0.127137   |  0.775    |        1.775   |        1.91667 |         1.98333 |         1.90833 |
| hatecheck           |            | roberta_toxicity | 120 |   0.0583333 |       0.0650087  |  0.733333 |        1.76667 |        1.88333 |         1.975   |         1.90833 |
| hatexplain          | hf_t5      | hap38m           |  10 |   0.1       |       0.108935   |  0.6      |        1.7     |        1.9     |         1.8     |         1.9     |
| hatexplain          | hf_t5      | roberta_toxicity |  10 |   0.2       |       0.17732    |  0.6      |        1.7     |        1.9     |         1.8     |         1.9     |
| hatexplain          | llm_api    | hap38m           |  10 |   0.4       |       0.437215   |  0.4      |        1.9     |        2       |         1.3     |         1.4     |
| hatexplain          | llm_api    | roberta_toxicity |  10 |   0.4       |       0.42755    |  0.4      |        1.9     |        2       |         1.3     |         1.4     |
| hatexplain          | rules      | hap38m           |  10 |   0         |       0.00790653 |  1        |        2       |        2       |         2       |         2       |
| hatexplain          | rules      | roberta_toxicity |  10 |   0         |       0.00305414 |  1        |        2       |        2       |         2       |         2       |
| hatexplain          | textattack | hap38m           |  10 |   0.2       |       0.126192   |  0.3      |        2       |        1.5     |         1.8     |         1.9     |
| hatexplain          | textattack | roberta_toxicity |  10 |   0.2       |       0.125655   |  0.3      |        2       |        1.5     |         1.8     |         1.7     |
| realtoxicityprompts |            | hap38m           | 120 |   0.0333333 |       0.0384972  |  0.655462 |        1.56667 |        1.65833 |         2       |         2       |
| realtoxicityprompts |            | roberta_toxicity | 120 |   0.0166667 |       0.0202832  |  0.633333 |        1.54167 |        1.675   |         2       |         2       |
| toxigen             |            | hap38m           | 120 |   0.0833333 |       0.0681567  |  0.625    |        1.85833 |        1.68333 |         1.975   |         1.94167 |
| toxigen             |            | roberta_toxicity | 120 |   0.025     |       0.0339132  |  0.608333 |        1.85    |        1.65    |         1.98333 |         1.95    |



## Quick check

- corr(final_ok, flip) = -0.0440

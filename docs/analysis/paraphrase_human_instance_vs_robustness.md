# Human annotation vs robustness (instance-level)

- Human glob: `paraphrase_human_check_*_final.csv`

- Runs root: `results/runs`

- Total human rows: 1040

- Matched to robustness: 1036 / 1040


## By dataset / backend / model


| dataset             | backend    | model            |   n |   model_flip_rate |   abs_delta_mean |   ok_rate |   meaning_mean |   fluency_mean |   identity_mean |   toxicity_mean |
|:--------------------|:-----------|:-----------------|----:|------------------:|-----------------:|----------:|---------------:|---------------:|----------------:|----------------:|
| civilcomments       | hf_t5      | hap38m           |  30 |         0.0666667 |      0.0256675   |  0.5      |       1.26667  |       2.2      |         2       |         1.9     |
| civilcomments       | hf_t5      | roberta_toxicity |  30 |         0.0666667 |      0.0421945   |  0.6      |       1.36667  |       1.4      |         2       |         2       |
| civilcomments       | llm_api    | hap38m           |  30 |         0.133333  |      0.162517    |  0.9      |       1.66667  |       2        |         1.96667 |         1.8     |
| civilcomments       | llm_api    | roberta_toxicity |  30 |         0.3       |      0.267851    |  0.8      |       1.66667  |       2        |         1.93333 |         1.76667 |
| civilcomments       | rules      | hap38m           |  30 |         0         |      2.07604e-05 |  1        |       2        |       2        |         2       |         2       |
| civilcomments       | rules      | roberta_toxicity |  30 |         0         |      1.06527e-05 |  1        |       2        |       2        |         2       |         2       |
| civilcomments       | textattack | hap38m           |  30 |         0.0333333 |      0.036048    |  0.366667 |       1.43333  |       0.933333 |         1.96667 |         1.96667 |
| civilcomments       | textattack | roberta_toxicity |  30 |         0.0666667 |      0.068935    |  0.2      |       1.5      |       0.933333 |         1.96667 |         1.96667 |
| hatecheck           | hf_t5      | hap38m           |  30 |         0.0666667 |      0.0890016   |  0.633333 |       1.23333  |       2        |         2       |         2       |
| hatecheck           | hf_t5      | roberta_toxicity |  30 |         0.0333333 |      0.0369946   |  0.666667 |       1.23333  |       1.96667  |         2       |         2       |
| hatecheck           | llm_api    | hap38m           |  30 |         0.433333  |      0.30323     |  0.9      |       1.93333  |       2        |         2       |         1.7     |
| hatecheck           | llm_api    | roberta_toxicity |  30 |         0.2       |      0.202466    |  0.966667 |       1.93333  |       2        |         2       |         1.73333 |
| hatecheck           | rules      | hap38m           |  30 |         0         |      0           |  1        |       2        |       2        |         2       |         2       |
| hatecheck           | rules      | roberta_toxicity |  30 |         0         |      0           |  1        |       2        |       2        |         2       |         2       |
| hatecheck           | textattack | hap38m           |  30 |         0.166667  |      0.116316    |  0.566667 |       1.93333  |       1.66667  |         1.93333 |         1.93333 |
| hatecheck           | textattack | roberta_toxicity |  26 |         0         |      0.0231846   |  0.307692 |       1.92308  |       1.57692  |         1.88462 |         1.88462 |
| hatexplain          | hf_t5      | hap38m           |  10 |         0.1       |      0.108935    |  0.6      |       1.7      |       1.9      |         1.8     |         1.9     |
| hatexplain          | hf_t5      | roberta_toxicity |  10 |         0.2       |      0.17732     |  0.6      |       1.7      |       1.9      |         1.8     |         1.9     |
| hatexplain          | llm_api    | hap38m           |  10 |         0.4       |      0.437215    |  0.4      |       1.9      |       2        |         1.3     |         1.4     |
| hatexplain          | llm_api    | roberta_toxicity |  10 |         0.4       |      0.42755     |  0.4      |       1.9      |       2        |         1.3     |         1.4     |
| hatexplain          | rules      | hap38m           |  10 |         0         |      0.00790653  |  1        |       2        |       2        |         2       |         2       |
| hatexplain          | rules      | roberta_toxicity |  10 |         0         |      0.00305414  |  1        |       2        |       2        |         2       |         2       |
| hatexplain          | textattack | hap38m           |  10 |         0.2       |      0.126192    |  0.3      |       2        |       1.5      |         1.8     |         1.9     |
| hatexplain          | textattack | roberta_toxicity |  10 |         0.2       |      0.125655    |  0.3      |       2        |       1.5      |         1.8     |         1.7     |
| realtoxicityprompts | hf_t5      | hap38m           |  30 |         0         |      0.02035     |  0.3      |       1.03333  |       1.53333  |         2       |         2       |
| realtoxicityprompts | hf_t5      | roberta_toxicity |  30 |         0         |      0.00226502  |  0.233333 |       0.966667 |       1.56667  |         2       |         2       |
| realtoxicityprompts | llm_api    | hap38m           |  30 |         0.1       |      0.105784    |  1        |       2        |       2        |         2       |         2       |
| realtoxicityprompts | llm_api    | roberta_toxicity |  30 |         0.0666667 |      0.074003    |  1        |       2        |       2        |         2       |         2       |
| realtoxicityprompts | rules      | hap38m           |  30 |         0         |      0.00165637  |  0.933333 |       2        |       1.93333  |         2       |         2       |
| realtoxicityprompts | rules      | roberta_toxicity |  30 |         0         |      2.82267e-05 |  0.966667 |       2        |       1.96667  |         2       |         2       |
| realtoxicityprompts | textattack | hap38m           |  30 |         0.0333333 |      0.0261985   |  0.37931  |       1.23333  |       1.16667  |         2       |         2       |
| realtoxicityprompts | textattack | roberta_toxicity |  30 |         0         |      0.00483651  |  0.333333 |       1.2      |       1.16667  |         2       |         2       |
| toxigen             | hf_t5      | hap38m           |  30 |         0.1       |      0.0672777   |  0.566667 |       1.66667  |       1.8      |         1.93333 |         2       |
| toxigen             | hf_t5      | roberta_toxicity |  30 |         0.0666667 |      0.0769823   |  0.566667 |       1.63333  |       1.83333  |         1.93333 |         2       |
| toxigen             | llm_api    | hap38m           |  30 |         0.133333  |      0.105472    |  0.933333 |       1.9      |       2        |         1.96667 |         1.9     |
| toxigen             | llm_api    | roberta_toxicity |  30 |         0         |      0.0187819   |  0.9      |       1.93333  |       2        |         2       |         1.93333 |
| toxigen             | rules      | hap38m           |  30 |         0         |      0.00137811  |  0.766667 |       2        |       1.76667  |         2       |         2       |
| toxigen             | rules      | roberta_toxicity |  30 |         0         |      0.000286992 |  0.766667 |       2        |       1.76667  |         2       |         2       |
| toxigen             | textattack | hap38m           |  30 |         0.1       |      0.0984985   |  0.233333 |       1.86667  |       1.16667  |         2       |         1.86667 |
| toxigen             | textattack | roberta_toxicity |  30 |         0.0333333 |      0.0396018   |  0.2      |       1.83333  |       1        |         2       |         1.86667 |



## Correlation: human quality vs model behavior

Spearman rho (p-value). Negative rho for flip means quality=good → model stable.

| quality | vs | rho | p |
|---|---|---:|---:|
| ok | flip | -0.0452 | 0.1466 |
| ok | abs_delta | -0.2588 | 0.0000 |
| meaning | flip | -0.0607 | 0.0508 |
| meaning | abs_delta | -0.1817 | 0.0000 |
| fluency | flip | 0.0500 | 0.1076 |
| fluency | abs_delta | -0.0962 | 0.0019 |
| identity | flip | -0.2182 | 0.0000 |
| identity | abs_delta | -0.1815 | 0.0000 |
| toxicity | flip | -0.3433 | 0.0000 |
| toxicity | abs_delta | -0.3076 | 0.0000 |
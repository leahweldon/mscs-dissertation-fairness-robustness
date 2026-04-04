# Human quality vs robustness (merged)

- Robustness CSV: `docs/analysis/paraphrase_robustness_summary.csv`

- Human summaries used: paraphrase_human_summary_civilcomments.csv, paraphrase_human_summary_hatecheck.csv, paraphrase_human_summary_hatexplain.csv, paraphrase_human_summary_realtoxicityprompts.csv, paraphrase_human_summary_toxigen.csv

- Rows after merge: 16


## By dataset / backend / model


| dataset       | backend    | model            |   n |   flip_rate |   mean_abs_delta |   ok_rate |   meaning_mean |   fluency_mean |   identity_mean |   toxicity_mean |
|:--------------|:-----------|:-----------------|----:|------------:|-----------------:|----------:|---------------:|---------------:|----------------:|----------------:|
| civilcomments | rules      | hap38m           |   1 |  0          |      0.000796065 |  1        |        2       |       2        |         2       |         2       |
| civilcomments | rules      | roberta_toxicity |   1 |  0          |      0.00026152  |  1        |        2       |       2        |         2       |         2       |
| civilcomments | textattack | hap38m           |   1 |  0.0275     |      0.0355979   |  0.366667 |        1.43333 |       0.933333 |         1.96667 |         1.96667 |
| civilcomments | textattack | roberta_toxicity |   1 |  0.065      |      0.0589428   |  0.2      |        1.5     |       0.933333 |         1.96667 |         1.96667 |
| hatecheck     | rules      | hap38m           |   1 |  0.00156495 |      0.00265334  |  1        |        2       |       2        |         2       |         2       |
| hatecheck     | rules      | roberta_toxicity |   1 |  0          |      0.000982968 |  1        |        2       |       2        |         2       |         2       |
| hatecheck     | textattack | hap38m           |   1 |  0.175      |      0.135862    |  0.566667 |        1.93333 |       1.66667  |         1.93333 |         1.93333 |
| hatecheck     | textattack | roberta_toxicity |   1 |  0.0825     |      0.0817629   |  0.3      |        1.9     |       1.56667  |         1.9     |         1.9     |
| hatexplain    | rules      | hap38m           |   1 |  0.0147727  |      0.0119846   |  1        |        2       |       2        |         2       |         2       |
| hatexplain    | rules      | roberta_toxicity |   1 |  0.00909091 |      0.00634555  |  1        |        2       |       2        |         2       |         2       |
| hatexplain    | textattack | hap38m           |   1 |  0.0925     |      0.0891164   |  0.3      |        2       |       1.5      |         1.8     |         1.9     |
| hatexplain    | textattack | roberta_toxicity |   1 |  0.0775     |      0.0819087   |  0.3      |        2       |       1.5      |         1.8     |         1.7     |
| toxigen       | rules      | hap38m           |   1 |  0.00708383 |      0.00586252  |  0.766667 |        2       |       1.76667  |         2       |         2       |
| toxigen       | rules      | roberta_toxicity |   1 |  0.00472255 |      0.00324275  |  0.766667 |        2       |       1.76667  |         2       |         2       |
| toxigen       | textattack | hap38m           |   1 |  0.066778   |      0.0646566   |  0.233333 |        1.86667 |       1.16667  |         2       |         1.86667 |
| toxigen       | textattack | roberta_toxicity |   1 |  0.0467446  |      0.0499145   |  0.2      |        1.83333 |       1        |         2       |         1.86667 |


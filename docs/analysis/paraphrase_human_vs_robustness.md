# Human quality vs robustness (merged)

- Robustness CSV: `docs/analysis/paraphrase_all_backends_summary.csv`

- Human summaries used: paraphrase_human_summary_civilcomments.csv, paraphrase_human_summary_hatecheck.csv, paraphrase_human_summary_hatexplain.csv, paraphrase_human_summary_realtoxicityprompts.csv, paraphrase_human_summary_toxigen.csv

- Rows after merge: 22


## By dataset / backend / model


| dataset             | backend   | model            |   n |   flip_rate |   mean_abs_delta |   ok_rate |   meaning_mean |   fluency_mean |   identity_mean |   toxicity_mean |
|:--------------------|:----------|:-----------------|----:|------------:|-----------------:|----------:|---------------:|---------------:|----------------:|----------------:|
| civilcomments       | hf_t5     | hap38m           |   1 |   0.025     |        0.0250603 |  0.5      |       1.26667  |        2.2     |         2       |         1.9     |
| civilcomments       | hf_t5     | roberta_toxicity |   1 |   0.025     |        0.0253424 |  0.6      |       1.36667  |        1.4     |         2       |         2       |
| civilcomments       | llm_api   | hap38m           |   2 |   0.0611657 |        0.0620769 |  0.9      |       1.66667  |        2       |         1.96667 |         1.8     |
| civilcomments       | llm_api   | roberta_toxicity |   2 |   0.0836166 |        0.0819414 |  0.8      |       1.66667  |        2       |         1.93333 |         1.76667 |
| hatecheck           | hf_t5     | hap38m           |   1 |   0.118729  |        0.0977118 |  0.633333 |       1.23333  |        2       |         2       |         2       |
| hatecheck           | hf_t5     | roberta_toxicity |   1 |   0.0501672 |        0.0487494 |  0.666667 |       1.23333  |        1.96667 |         2       |         2       |
| hatecheck           | llm_api   | hap38m           |   1 |   0.393     |        0.336652  |  0.9      |       1.93333  |        2       |         2       |         1.7     |
| hatecheck           | llm_api   | roberta_toxicity |   1 |   0.201     |        0.202716  |  0.966667 |       1.93333  |        2       |         2       |         1.73333 |
| hatexplain          | hf_t5     | hap38m           |   1 |   0.100334  |        0.088364  |  0.6      |       1.7      |        1.9     |         1.8     |         1.9     |
| hatexplain          | hf_t5     | roberta_toxicity |   1 |   0.0769231 |        0.0662318 |  0.6      |       1.7      |        1.9     |         1.8     |         1.9     |
| hatexplain          | llm_api   | hap38m           |   1 |   0.423333  |        0.39207   |  0.4      |       1.9      |        2       |         1.3     |         1.4     |
| hatexplain          | llm_api   | roberta_toxicity |   1 |   0.330833  |        0.326414  |  0.4      |       1.9      |        2       |         1.3     |         1.4     |
| realtoxicityprompts | hf_t5     | hap38m           |   2 |   0.0503356 |        0.0453589 |  0.3      |       1.03333  |        1.53333 |         2       |         2       |
| realtoxicityprompts | hf_t5     | roberta_toxicity |   2 |   0.033557  |        0.0354001 |  0.233333 |       0.966667 |        1.56667 |         2       |         2       |
| toxigen             | hf_t5     | hap38m           |   2 |   0.0483333 |        0.0442327 |  0.566667 |       1.66667  |        1.8     |         1.93333 |         2       |
| toxigen             | hf_t5     | roberta_toxicity |   2 |   0.0366667 |        0.0430073 |  0.566667 |       1.63333  |        1.83333 |         1.93333 |         2       |


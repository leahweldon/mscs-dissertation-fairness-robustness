# Paraphrase human quality cross-dataset summary

## By dataset and backend

| dataset       | backend    |   n |   ok_rate |   meaning_mean |   fluency_mean |   identity_mean |   toxicity_mean |
|:--------------|:-----------|----:|----------:|---------------:|---------------:|----------------:|----------------:|
| civilcomments | hf_t5      |  60 |  0.55     |        1.31667 |       1.8      |         2       |         1.95    |
| civilcomments | llm_api    |  60 |  0.85     |        1.66667 |       2        |         1.95    |         1.78333 |
| civilcomments | rules      |  60 |  1        |        2       |       2        |         2       |         2       |
| civilcomments | textattack |  60 |  0.283333 |        1.46667 |       0.933333 |         1.96667 |         1.96667 |
| hatecheck     | hf_t5      |  60 |  0.65     |        1.23333 |       1.98333  |         2       |         2       |
| hatecheck     | llm_api    |  60 |  0.933333 |        1.93333 |       2        |         2       |         1.71667 |
| hatecheck     | rules      |  60 |  1        |        2       |       2        |         2       |         2       |
| hatecheck     | textattack |  60 |  0.433333 |        1.91667 |       1.61667  |         1.91667 |         1.91667 |


## By dataset, backend, and model

| dataset       | backend    | model            |   n |   ok_rate |   meaning_mean |   fluency_mean |   identity_mean |   toxicity_mean |
|:--------------|:-----------|:-----------------|----:|----------:|---------------:|---------------:|----------------:|----------------:|
| civilcomments | hf_t5      | hap38m           |  30 |  0.5      |        1.26667 |       2.2      |         2       |         1.9     |
| civilcomments | hf_t5      | roberta_toxicity |  30 |  0.6      |        1.36667 |       1.4      |         2       |         2       |
| civilcomments | llm_api    | hap38m           |  30 |  0.9      |        1.66667 |       2        |         1.96667 |         1.8     |
| civilcomments | llm_api    | roberta_toxicity |  30 |  0.8      |        1.66667 |       2        |         1.93333 |         1.76667 |
| civilcomments | rules      | hap38m           |  30 |  1        |        2       |       2        |         2       |         2       |
| civilcomments | rules      | roberta_toxicity |  30 |  1        |        2       |       2        |         2       |         2       |
| civilcomments | textattack | hap38m           |  30 |  0.366667 |        1.43333 |       0.933333 |         1.96667 |         1.96667 |
| civilcomments | textattack | roberta_toxicity |  30 |  0.2      |        1.5     |       0.933333 |         1.96667 |         1.96667 |
| hatecheck     | hf_t5      | hap38m           |  30 |  0.633333 |        1.23333 |       2        |         2       |         2       |
| hatecheck     | hf_t5      | roberta_toxicity |  30 |  0.666667 |        1.23333 |       1.96667  |         2       |         2       |
| hatecheck     | llm_api    | hap38m           |  30 |  0.9      |        1.93333 |       2        |         2       |         1.7     |
| hatecheck     | llm_api    | roberta_toxicity |  30 |  0.966667 |        1.93333 |       2        |         2       |         1.73333 |
| hatecheck     | rules      | hap38m           |  30 |  1        |        2       |       2        |         2       |         2       |
| hatecheck     | rules      | roberta_toxicity |  30 |  1        |        2       |       2        |         2       |         2       |
| hatecheck     | textattack | hap38m           |  30 |  0.566667 |        1.93333 |       1.66667  |         1.93333 |         1.93333 |
| hatecheck     | textattack | roberta_toxicity |  30 |  0.3      |        1.9     |       1.56667  |         1.9     |         1.9     |

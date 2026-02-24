# Paraphrase human quality summary (CivilComments)

## Overall

| backend   |   n |   ok_rate |   meaning_mean |   fluency_mean |   identity_mean |   toxicity_mean |
|:----------|----:|----------:|---------------:|---------------:|----------------:|----------------:|
| ALL       | 240 |     0.754 |          1.771 |            1.9 |           1.979 |           1.908 |


## By backend

| backend    |   n |   ok_rate |   meaning_mean |   fluency_mean |   identity_mean |   toxicity_mean |
|:-----------|----:|----------:|---------------:|---------------:|----------------:|----------------:|
| hf_t5      |  60 |     0.65  |          1.233 |          1.983 |           2     |           2     |
| llm_api    |  60 |     0.933 |          1.933 |          2     |           2     |           1.717 |
| rules      |  60 |     1     |          2     |          2     |           2     |           2     |
| textattack |  60 |     0.433 |          1.917 |          1.617 |           1.917 |           1.917 |


## By backend and model

| backend    | model            |   n |   ok_rate |   meaning_mean |   fluency_mean |   identity_mean |   toxicity_mean |
|:-----------|:-----------------|----:|----------:|---------------:|---------------:|----------------:|----------------:|
| hf_t5      | hap38m           |  30 |     0.633 |          1.233 |          2     |           2     |           2     |
| hf_t5      | roberta_toxicity |  30 |     0.667 |          1.233 |          1.967 |           2     |           2     |
| llm_api    | hap38m           |  30 |     0.9   |          1.933 |          2     |           2     |           1.7   |
| llm_api    | roberta_toxicity |  30 |     0.967 |          1.933 |          2     |           2     |           1.733 |
| rules      | hap38m           |  30 |     1     |          2     |          2     |           2     |           2     |
| rules      | roberta_toxicity |  30 |     1     |          2     |          2     |           2     |           2     |
| textattack | hap38m           |  30 |     0.567 |          1.933 |          1.667 |           1.933 |           1.933 |
| textattack | roberta_toxicity |  30 |     0.3   |          1.9   |          1.567 |           1.9   |           1.9   |


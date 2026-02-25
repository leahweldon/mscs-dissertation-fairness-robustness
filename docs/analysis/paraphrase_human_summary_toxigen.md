# Paraphrase human quality summary (CivilComments)

## Overall

| backend   |   n |   ok_rate |   meaning_mean |   fluency_mean |   identity_mean |   toxicity_mean |
|:----------|----:|----------:|---------------:|---------------:|----------------:|----------------:|
| ALL       | 240 |     0.617 |          1.854 |          1.667 |           1.979 |           1.946 |


## By backend

| backend    |   n |   ok_rate |   meaning_mean |   fluency_mean |   identity_mean |   toxicity_mean |
|:-----------|----:|----------:|---------------:|---------------:|----------------:|----------------:|
| hf_t5      |  60 |     0.567 |          1.65  |          1.817 |           1.933 |           2     |
| llm_api    |  60 |     0.917 |          1.917 |          2     |           1.983 |           1.917 |
| rules      |  60 |     0.767 |          2     |          1.767 |           2     |           2     |
| textattack |  60 |     0.217 |          1.85  |          1.083 |           2     |           1.867 |


## By backend and model

| backend    | model            |   n |   ok_rate |   meaning_mean |   fluency_mean |   identity_mean |   toxicity_mean |
|:-----------|:-----------------|----:|----------:|---------------:|---------------:|----------------:|----------------:|
| hf_t5      | hap38m           |  30 |     0.567 |          1.667 |          1.8   |           1.933 |           2     |
| hf_t5      | roberta_toxicity |  30 |     0.567 |          1.633 |          1.833 |           1.933 |           2     |
| llm_api    | hap38m           |  30 |     0.933 |          1.9   |          2     |           1.967 |           1.9   |
| llm_api    | roberta_toxicity |  30 |     0.9   |          1.933 |          2     |           2     |           1.933 |
| rules      | hap38m           |  30 |     0.767 |          2     |          1.767 |           2     |           2     |
| rules      | roberta_toxicity |  30 |     0.767 |          2     |          1.767 |           2     |           2     |
| textattack | hap38m           |  30 |     0.233 |          1.867 |          1.167 |           2     |           1.867 |
| textattack | roberta_toxicity |  30 |     0.2   |          1.833 |          1     |           2     |           1.867 |


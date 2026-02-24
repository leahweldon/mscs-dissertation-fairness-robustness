# Paraphrase human quality summary (CivilComments)

## Overall

| backend   |   n |   ok_rate |   meaning_mean |   fluency_mean |   identity_mean |   toxicity_mean |
|:----------|----:|----------:|---------------:|---------------:|----------------:|----------------:|
| ALL       |  80 |     0.575 |            1.9 |           1.85 |           1.725 |           1.775 |


## By backend

| backend    |   n |   ok_rate |   meaning_mean |   fluency_mean |   identity_mean |   toxicity_mean |
|:-----------|----:|----------:|---------------:|---------------:|----------------:|----------------:|
| hf_t5      |  20 |       0.6 |            1.7 |            1.9 |             1.8 |             1.9 |
| llm_api    |  20 |       0.4 |            1.9 |            2   |             1.3 |             1.4 |
| rules      |  20 |       1   |            2   |            2   |             2   |             2   |
| textattack |  20 |       0.3 |            2   |            1.5 |             1.8 |             1.8 |


## By backend and model

| backend    | model            |   n |   ok_rate |   meaning_mean |   fluency_mean |   identity_mean |   toxicity_mean |
|:-----------|:-----------------|----:|----------:|---------------:|---------------:|----------------:|----------------:|
| hf_t5      | hap38m           |  10 |       0.6 |            1.7 |            1.9 |             1.8 |             1.9 |
| hf_t5      | roberta_toxicity |  10 |       0.6 |            1.7 |            1.9 |             1.8 |             1.9 |
| llm_api    | hap38m           |  10 |       0.4 |            1.9 |            2   |             1.3 |             1.4 |
| llm_api    | roberta_toxicity |  10 |       0.4 |            1.9 |            2   |             1.3 |             1.4 |
| rules      | hap38m           |  10 |       1   |            2   |            2   |             2   |             2   |
| rules      | roberta_toxicity |  10 |       1   |            2   |            2   |             2   |             2   |
| textattack | hap38m           |  10 |       0.3 |            2   |            1.5 |             1.8 |             1.9 |
| textattack | roberta_toxicity |  10 |       0.3 |            2   |            1.5 |             1.8 |             1.7 |


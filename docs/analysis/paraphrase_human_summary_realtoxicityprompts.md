# Paraphrase human quality summary (CivilComments)

## Overall

| backend   |   n |   ok_rate |   meaning_mean |   fluency_mean |   identity_mean |   toxicity_mean |
|:----------|----:|----------:|---------------:|---------------:|----------------:|----------------:|
| ALL       | 239 |     0.644 |          1.554 |          1.667 |               2 |               2 |


## By backend

| backend    |   n |   ok_rate |   meaning_mean |   fluency_mean |   identity_mean |   toxicity_mean |
|:-----------|----:|----------:|---------------:|---------------:|----------------:|----------------:|
| hf_t5      |  60 |     0.267 |          1     |          1.55  |               2 |               2 |
| llm_api    |  60 |     1     |          2     |          2     |               2 |               2 |
| rules      |  60 |     0.95  |          2     |          1.95  |               2 |               2 |
| textattack |  59 |     0.356 |          1.217 |          1.167 |               2 |               2 |


## By backend and model

| backend    | model            |   n |   ok_rate |   meaning_mean |   fluency_mean |   identity_mean |   toxicity_mean |
|:-----------|:-----------------|----:|----------:|---------------:|---------------:|----------------:|----------------:|
| hf_t5      | hap38m           |  30 |     0.3   |          1.033 |          1.533 |               2 |               2 |
| hf_t5      | roberta_toxicity |  30 |     0.233 |          0.967 |          1.567 |               2 |               2 |
| llm_api    | hap38m           |  30 |     1     |          2     |          2     |               2 |               2 |
| llm_api    | roberta_toxicity |  30 |     1     |          2     |          2     |               2 |               2 |
| rules      | hap38m           |  30 |     0.933 |          2     |          1.933 |               2 |               2 |
| rules      | roberta_toxicity |  30 |     0.967 |          2     |          1.967 |               2 |               2 |
| textattack | hap38m           |  29 |     0.379 |          1.233 |          1.167 |               2 |               2 |
| textattack | roberta_toxicity |  30 |     0.333 |          1.2   |          1.167 |               2 |               2 |


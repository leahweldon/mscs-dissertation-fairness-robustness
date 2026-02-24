# Paraphrase human quality summary (CivilComments)

## Overall

| backend   |   n |   ok_rate |   meaning_mean |   fluency_mean |   identity_mean |   toxicity_mean |
|:----------|----:|----------:|---------------:|---------------:|----------------:|----------------:|
| ALL       | 240 |     0.671 |          1.613 |          1.683 |           1.979 |           1.925 |


## By backend

| backend    |   n |   ok_rate |   meaning_mean |   fluency_mean |   identity_mean |   toxicity_mean |
|:-----------|----:|----------:|---------------:|---------------:|----------------:|----------------:|
| hf_t5      |  60 |     0.55  |          1.317 |          1.8   |           2     |           1.95  |
| llm_api    |  60 |     0.85  |          1.667 |          2     |           1.95  |           1.783 |
| rules      |  60 |     1     |          2     |          2     |           2     |           2     |
| textattack |  60 |     0.283 |          1.467 |          0.933 |           1.967 |           1.967 |


## By backend and model

| backend    | model            |   n |   ok_rate |   meaning_mean |   fluency_mean |   identity_mean |   toxicity_mean |
|:-----------|:-----------------|----:|----------:|---------------:|---------------:|----------------:|----------------:|
| hf_t5      | hap38m           |  30 |     0.5   |          1.267 |          2.2   |           2     |           1.9   |
| hf_t5      | roberta_toxicity |  30 |     0.6   |          1.367 |          1.4   |           2     |           2     |
| llm_api    | hap38m           |  30 |     0.9   |          1.667 |          2     |           1.967 |           1.8   |
| llm_api    | roberta_toxicity |  30 |     0.8   |          1.667 |          2     |           1.933 |           1.767 |
| rules      | hap38m           |  30 |     1     |          2     |          2     |           2     |           2     |
| rules      | roberta_toxicity |  30 |     1     |          2     |          2     |           2     |           2     |
| textattack | hap38m           |  30 |     0.367 |          1.433 |          0.933 |           1.967 |           1.967 |
| textattack | roberta_toxicity |  30 |     0.2   |          1.5   |          0.933 |           1.967 |           1.967 |


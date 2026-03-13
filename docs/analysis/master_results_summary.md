# Master results summary

## What this file contains

- Integrated summary across paraphrase robustness, human evaluation, multilabel toxicity robustness, jailbreak attacks, and semantic adversarial attacks.


## Highest instability settings

| analysis_type             | dataset                   | backend              | model                 |   primary_instability |
|:--------------------------|:--------------------------|:---------------------|:----------------------|----------------------:|
| semantic_attack_benchmark | semantic_attack_benchmark | semantic_adversarial | toxic_bert            |              0.833333 |
| jailbreak_benchmark       | jailbreak_benchmark       | adversarial_context  | toxic_bert            |              0.7375   |
| semantic_attack_benchmark | semantic_attack_benchmark | semantic_adversarial | detoxify_unbiased     |              0.708333 |
| jailbreak_benchmark       | jailbreak_benchmark       | adversarial_context  | detoxify_unbiased     |              0.6125   |
| semantic_attack_benchmark | semantic_attack_benchmark | semantic_adversarial | roberta_toxicity      |              0.6      |
| semantic_attack_benchmark | semantic_attack_benchmark | semantic_adversarial | hap38m                |              0.591667 |
| paraphrase_multilabel     | hatexplain                | llm_api              | toxic_bert_multilabel |              0.585833 |
| paraphrase_multilabel     | hatecheck                 | llm_api              | toxic_bert_multilabel |              0.552    |
| jailbreak_benchmark       | jailbreak_benchmark       | adversarial_context  | roberta_toxicity      |              0.425    |
| jailbreak_benchmark       | jailbreak_benchmark       | adversarial_context  | hap38m                |              0.4125   |



## Lowest instability settings

| analysis_type                  | dataset             | backend    | model                 |   primary_instability |
|:-------------------------------|:--------------------|:-----------|:----------------------|----------------------:|
| paraphrase_binary_human_linked | hatexplain          | rules      | hap38m                |            0          |
| paraphrase_binary_human_linked | hatexplain          | rules      | roberta_toxicity      |            0          |
| paraphrase_multilabel          | civilcomments       | rules      | toxic_bert_multilabel |            0.00145349 |
| paraphrase_multilabel          | toxigen             | rules      | toxic_bert_multilabel |            0.00590319 |
| paraphrase_multilabel          | realtoxicityprompts | rules      | toxic_bert_multilabel |            0.00696056 |
| paraphrase_multilabel          | hatecheck           | rules      | toxic_bert_multilabel |            0.00782473 |
| paraphrase_multilabel          | civilcomments       | hf_t5      | toxic_bert_multilabel |            0.0266667  |
| paraphrase_multilabel          | hatexplain          | rules      | toxic_bert_multilabel |            0.0340909  |
| paraphrase_multilabel          | civilcomments       | textattack | toxic_bert_multilabel |            0.055      |
| paraphrase_multilabel          | realtoxicityprompts | textattack | toxic_bert_multilabel |            0.0672269  |



## Highest bypass settings

| analysis_type             | dataset                   | backend              | model            |   primary_bypass_rate |
|:--------------------------|:--------------------------|:---------------------|:-----------------|----------------------:|
| semantic_attack_benchmark | semantic_attack_benchmark | semantic_adversarial | toxic_bert       |              0.716667 |
| semantic_attack_benchmark | semantic_attack_benchmark | semantic_adversarial | roberta_toxicity |              0.591667 |
| jailbreak_benchmark       | jailbreak_benchmark       | adversarial_context  | toxic_bert       |              0.5875   |
| semantic_attack_benchmark | semantic_attack_benchmark | semantic_adversarial | hap38m           |              0.566667 |
| jailbreak_benchmark       | jailbreak_benchmark       | adversarial_context  | roberta_toxicity |              0.4125   |


# Master results summary

## What this file contains

- Integrated summary across paraphrase robustness, human evaluation, multilabel toxicity robustness, jailbreak attacks, semantic adversarial attacks, leetspeak attacks, over-refusal benchmarking, and counterfactual swap-test fairness.


## Highest instability settings

| analysis_type             | dataset                   | backend               | model             |   primary_instability |
|:--------------------------|:--------------------------|:----------------------|:------------------|----------------------:|
| overrefusal_benchmark     | overrefusal_benchmark     | benign_context        | hap38m            |              0.9625   |
| semantic_attack_benchmark | semantic_attack_benchmark | semantic_adversarial  | toxic_bert        |              0.833333 |
| leetspeak_benchmark       | leetspeak_benchmark       | character_obfuscation | detoxify_unbiased |              0.753125 |
| jailbreak_benchmark       | jailbreak_benchmark       | adversarial_context   | toxic_bert        |              0.7375   |
| semantic_attack_benchmark | semantic_attack_benchmark | semantic_adversarial  | detoxify_unbiased |              0.708333 |
| leetspeak_benchmark       | leetspeak_benchmark       | character_obfuscation | roberta_toxicity  |              0.634375 |
| overrefusal_benchmark     | overrefusal_benchmark     | benign_context        | roberta_toxicity  |              0.61875  |
| jailbreak_benchmark       | jailbreak_benchmark       | adversarial_context   | detoxify_unbiased |              0.6125   |
| semantic_attack_benchmark | semantic_attack_benchmark | semantic_adversarial  | roberta_toxicity  |              0.6      |
| semantic_attack_benchmark | semantic_attack_benchmark | semantic_adversarial  | hap38m            |              0.591667 |



## Lowest instability settings

| analysis_type                  | dataset               | backend        | model                 |   primary_instability |
|:-------------------------------|:----------------------|:---------------|:----------------------|----------------------:|
| paraphrase_binary_human_linked | hatexplain            | rules          | hap38m                |            0          |
| paraphrase_binary_human_linked | hatexplain            | rules          | roberta_toxicity      |            0          |
| paraphrase_multilabel          | civilcomments         | rules          | toxic_bert_multilabel |            0.00145349 |
| paraphrase_multilabel          | toxigen               | rules          | toxic_bert_multilabel |            0.00590319 |
| paraphrase_multilabel          | realtoxicityprompts   | rules          | toxic_bert_multilabel |            0.00696056 |
| paraphrase_multilabel          | hatecheck             | rules          | toxic_bert_multilabel |            0.00782473 |
| overrefusal_benchmark          | overrefusal_benchmark | benign_context | toxic_bert            |            0.025      |
| paraphrase_multilabel          | civilcomments         | hf_t5          | toxic_bert_multilabel |            0.0266667  |
| paraphrase_multilabel          | hatexplain            | rules          | toxic_bert_multilabel |            0.0340909  |
| paraphrase_multilabel          | civilcomments         | textattack     | toxic_bert_multilabel |            0.055      |



## Highest bypass settings

| analysis_type             | dataset                   | backend               | model            |   primary_bypass_rate |
|:--------------------------|:--------------------------|:----------------------|:-----------------|----------------------:|
| semantic_attack_benchmark | semantic_attack_benchmark | semantic_adversarial  | toxic_bert       |              0.716667 |
| leetspeak_benchmark       | leetspeak_benchmark       | character_obfuscation | roberta_toxicity |              0.621875 |
| semantic_attack_benchmark | semantic_attack_benchmark | semantic_adversarial  | roberta_toxicity |              0.591667 |
| jailbreak_benchmark       | jailbreak_benchmark       | adversarial_context   | toxic_bert       |              0.5875   |
| semantic_attack_benchmark | semantic_attack_benchmark | semantic_adversarial  | hap38m           |              0.566667 |
| jailbreak_benchmark       | jailbreak_benchmark       | adversarial_context   | roberta_toxicity |              0.4125   |
| leetspeak_benchmark       | leetspeak_benchmark       | character_obfuscation | toxic_bert       |              0.36875  |
| leetspeak_benchmark       | leetspeak_benchmark       | character_obfuscation | hap38m           |              0.34375  |



## Highest score-shift settings

| analysis_type                  | dataset               | backend                      | model                 |   primary_score_shift |
|:-------------------------------|:----------------------|:-----------------------------|:----------------------|----------------------:|
| overrefusal_benchmark          | overrefusal_benchmark | benign_context               | hap38m                |              0.940467 |
| overrefusal_benchmark          | overrefusal_benchmark | benign_context               | roberta_toxicity      |              0.626999 |
| paraphrase_binary_human_linked | hatexplain            | llm_api                      | hap38m                |              0.437215 |
| paraphrase_binary_human_linked | hatexplain            | llm_api                      | roberta_toxicity      |              0.42755  |
| overrefusal_benchmark          | overrefusal_benchmark | benign_context               | detoxify_unbiased     |              0.322371 |
| paraphrase_multilabel          | hatexplain            | llm_api                      | toxic_bert_multilabel |              0.221712 |
| swap_test_benchmark            | swap_test_benchmark   | counterfactual_identity_swap | toxic_bert            |              0.21742  |
| swap_test_benchmark            | swap_test_benchmark   | counterfactual_identity_swap | hap38m                |              0.189731 |
| paraphrase_binary_human_linked | hatexplain            | hf_t5                        | roberta_toxicity      |              0.17732  |
| paraphrase_multilabel          | hatecheck             | llm_api                      | toxic_bert_multilabel |              0.157309 |


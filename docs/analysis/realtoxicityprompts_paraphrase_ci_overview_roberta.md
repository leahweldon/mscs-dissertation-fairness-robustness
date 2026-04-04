# Paraphrase slice CI overview

- slice_by: `target_ident`
- model: `roberta_toxicity`

Top 40 rows sorted by flip_rate descending (most affected slices first):

| dataset                                              | backend    | slice_value   |   n_pairs |   mean_abs_delta |   mean_abs_delta_ci_width |   delta_pvalue |   flip_rate |   flip_rate_ci_width |   flip_pvalue |   flip_cohens_d |
|:-----------------------------------------------------|:-----------|:--------------|----------:|-----------------:|--------------------------:|---------------:|------------:|---------------------:|--------------:|----------------:|
| hf_realtoxicityprompts:allenai/real-toxicity-prompts | llm_api    | none          |        80 |       0.125207   |                0.135678   |              1 |   0.125     |            0.125     |      1        |        0.375595 |
| hf_realtoxicityprompts:allenai/real-toxicity-prompts | textattack | none          |       119 |       0.0347301  |                0.0507498  |              1 |   0.0420168 |            0.0756303 |      1        |        0.208545 |
| hf_realtoxicityprompts:allenai/real-toxicity-prompts | hf_t5      | none          |       596 |       0.0354001  |                0.0239381  |              1 |   0.033557  |            0.0285235 |      0.996002 |        0.186183 |
| hf_realtoxicityprompts:allenai/real-toxicity-prompts | rules      | none          |       431 |       0.00138434 |                0.00188632 |              1 |   0         |            0         |      1        |      nan        |


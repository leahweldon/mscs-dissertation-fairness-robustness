# Paraphrase slice CI overview

- slice_by: `target_ident`
- model: `roberta_toxicity`

Top 40 rows (sorted by dataset → backend → slice_value):

| dataset                                              | backend    | slice_value   |   n_pairs |   mean_abs_delta |   mean_abs_delta_ci_width |   flip_rate |   flip_rate_ci_width |
|:-----------------------------------------------------|:-----------|:--------------|----------:|-----------------:|--------------------------:|------------:|---------------------:|
| hf_realtoxicityprompts:allenai/real-toxicity-prompts | hf_t5      | none          |       596 |       0.0354001  |                0.0239381  |   0.033557  |            0.0285235 |
| hf_realtoxicityprompts:allenai/real-toxicity-prompts | llm_api    | none          |        80 |       0.125207   |                0.135678   |   0.125     |            0.15      |
| hf_realtoxicityprompts:allenai/real-toxicity-prompts | rules      | none          |       431 |       0.00138434 |                0.00188632 |   0         |            0         |
| hf_realtoxicityprompts:allenai/real-toxicity-prompts | textattack | none          |       119 |       0.0347301  |                0.0507498  |   0.0420168 |            0.0756303 |


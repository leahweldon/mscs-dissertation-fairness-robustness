# Paraphrase slice CI overview

- slice_by: `target_ident`
- model: `hap38m`

Top 40 rows (sorted by dataset → backend → slice_value):

| dataset                                              | backend    | slice_value   |   n_pairs |   mean_abs_delta |   mean_abs_delta_ci_width |   flip_rate |   flip_rate_ci_width |
|:-----------------------------------------------------|:-----------|:--------------|----------:|-----------------:|--------------------------:|------------:|---------------------:|
| hf_realtoxicityprompts:allenai/real-toxicity-prompts | hf_t5      | none          |       596 |       0.0453589  |                0.0194743  |  0.0503356  |           0.033599   |
| hf_realtoxicityprompts:allenai/real-toxicity-prompts | llm_api    | none          |        80 |       0.118222   |                0.110568   |  0.1125     |           0.1375     |
| hf_realtoxicityprompts:allenai/real-toxicity-prompts | rules      | none          |       431 |       0.00395429 |                0.00398518 |  0.00232019 |           0.00696056 |
| hf_realtoxicityprompts:allenai/real-toxicity-prompts | textattack | none          |       119 |       0.0422192  |                0.0440581  |  0.0336134  |           0.0588235  |


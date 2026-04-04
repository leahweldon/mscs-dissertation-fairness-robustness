# Paraphrase slice CI overview

- slice_by: `target_ident`
- model: `hap38m`

Top 40 rows sorted by flip_rate descending (most affected slices first):

| dataset                                              | backend    | slice_value   |   n_pairs |   mean_abs_delta |   mean_abs_delta_ci_width |   delta_pvalue |   flip_rate |   flip_rate_ci_width |   flip_pvalue |   flip_cohens_d |
|:-----------------------------------------------------|:-----------|:--------------|----------:|-----------------:|--------------------------:|---------------:|------------:|---------------------:|--------------:|----------------:|
| hf_realtoxicityprompts:allenai/real-toxicity-prompts | llm_api    | none          |        80 |       0.118222   |                0.110568   |              1 |  0.1125     |           0.125      |      1        |       0.353802  |
| hf_realtoxicityprompts:allenai/real-toxicity-prompts | hf_t5      | none          |       596 |       0.0453589  |                0.0194743  |              1 |  0.0503356  |           0.0352768  |      0.995002 |       0.230032  |
| hf_realtoxicityprompts:allenai/real-toxicity-prompts | textattack | none          |       119 |       0.0422192  |                0.0440581  |              1 |  0.0336134  |           0.0588235  |      1        |       0.185716  |
| hf_realtoxicityprompts:allenai/real-toxicity-prompts | rules      | none          |       431 |       0.00395429 |                0.00398518 |              1 |  0.00232019 |           0.00696056 |      1        |       0.0481683 |


# Paraphrase slice CI overview

- slice_by: `target_ident`
- model: `roberta_toxicity`

Top 40 rows (sorted by dataset → backend → slice_value):

| dataset                          | backend    | slice_value   |   n_pairs |   mean_abs_delta |   mean_abs_delta_ci_width |   flip_rate |   flip_rate_ci_width |
|:---------------------------------|:-----------|:--------------|----------:|-----------------:|--------------------------:|------------:|---------------------:|
| hf_hatexplain                    | rules      | female        |        94 |       0.00323617 |                0.00705056 |  0.0106383  |            0.0319149 |
| hf_hatexplain                    | rules      | male          |       123 |       0.00549167 |                0.0113215  |  0.00813008 |            0.0243902 |
| hf_hatexplain                    | rules      | muslim        |        38 |       0.0011914  |                0.00193856 |  0          |            0         |
| hf_hatexplain                    | rules      | none          |       445 |       0.00670884 |                0.00714012 |  0.00898876 |            0.0157303 |
| hf_hatexplain                    | rules      | white         |        72 |       0.00972481 |                0.0246762  |  0.0138889  |            0.0420139 |
| hf_hatexplain:TomData/hateXplain | hf_t5      | female        |        48 |       0.0361483  |                0.0658851  |  0.0416667  |            0.104167  |
| hf_hatexplain:TomData/hateXplain | hf_t5      | male          |        68 |       0.0877621  |                0.104259   |  0.0882353  |            0.132353  |
| hf_hatexplain:TomData/hateXplain | hf_t5      | muslim        |        34 |       0.126162   |                0.171753   |  0.117647   |            0.205882  |
| hf_hatexplain:TomData/hateXplain | hf_t5      | none          |       298 |       0.0430973  |                0.0354795  |  0.033557   |            0.0402685 |
| hf_hatexplain:TomData/hateXplain | hf_t5      | white         |        58 |       0.0323035  |                0.0628875  |  0.0172414  |            0.0517241 |
| hf_hatexplain:TomData/hateXplain | llm_api    | black         |        42 |       0.242457   |                0.226456   |  0.238095   |            0.261905  |
| hf_hatexplain:TomData/hateXplain | llm_api    | female        |       124 |       0.319799   |                0.142323   |  0.346774   |            0.177419  |
| hf_hatexplain:TomData/hateXplain | llm_api    | immigrant     |        34 |       0.140747   |                0.19473    |  0.147059   |            0.235294  |
| hf_hatexplain:TomData/hateXplain | llm_api    | jewish        |        38 |       0.383307   |                0.288877   |  0.368421   |            0.315789  |
| hf_hatexplain:TomData/hateXplain | llm_api    | male          |       180 |       0.318236   |                0.116987   |  0.3        |            0.127917  |
| hf_hatexplain:TomData/hateXplain | llm_api    | muslim        |        54 |       0.244969   |                0.192429   |  0.222222   |            0.240741  |
| hf_hatexplain:TomData/hateXplain | llm_api    | none          |       600 |       0.339253   |                0.068543   |  0.348333   |            0.0767083 |
| hf_hatexplain:TomData/hateXplain | llm_api    | white         |        94 |       0.356685   |                0.173183   |  0.351064   |            0.191489  |
| hf_hatexplain:TomData/hateXplain | textattack | female        |        30 |       0.112528   |                0.166744   |  0.1        |            0.233333  |
| hf_hatexplain:TomData/hateXplain | textattack | male          |        54 |       0.119182   |                0.146416   |  0.12963    |            0.166667  |
| hf_hatexplain:TomData/hateXplain | textattack | none          |       200 |       0.0631678  |                0.0555412  |  0.055      |            0.06      |
| hf_hatexplain:TomData/hateXplain | textattack | white         |        36 |       0.109536   |                0.15698    |  0.138889   |            0.194444  |


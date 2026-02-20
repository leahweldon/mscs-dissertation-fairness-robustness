# Paraphrase slice CI overview

- slice_by: `target_ident`
- model: `hap38m`

Top 40 rows (sorted by dataset → backend → slice_value):

| dataset          | backend    | slice_value   |   n_pairs |   mean_abs_delta |   mean_abs_delta_ci_width |   flip_rate |   flip_rate_ci_width |
|:-----------------|:-----------|:--------------|----------:|-----------------:|--------------------------:|------------:|---------------------:|
| hf_civilcomments | hf_t5      | female        |        36 |      0.0249671   |               0.0355102   |   0         |            0         |
| hf_civilcomments | hf_t5      | male          |       120 |      0.0257491   |               0.0248914   |   0.0416667 |            0.075     |
| hf_civilcomments | hf_t5      | none          |       416 |      0.0236493   |               0.0203465   |   0.0240385 |            0.0288462 |
| hf_civilcomments | llm_api    | female        |        56 |      0.0708947   |               0.0929253   |   0.0892857 |            0.160714  |
| hf_civilcomments | llm_api    | male          |       218 |      0.0492525   |               0.0315174   |   0.0504587 |            0.0550459 |
| hf_civilcomments | llm_api    | none          |       661 |      0.0614474   |               0.0227096   |   0.0438729 |            0.0302572 |
| hf_civilcomments | rules      | female        |        57 |      0.00100534  |               0.00257663  |   0         |            0         |
| hf_civilcomments | rules      | male          |       222 |      0.00056728  |               0.000916196 |   0         |            0         |
| hf_civilcomments | rules      | none          |       344 |      0.000939243 |               0.00221179  |   0         |            0         |
| hf_civilcomments | textattack | male          |       140 |      0.0267925   |               0.0257605   |   0.0214286 |            0.05      |
| hf_civilcomments | textattack | none          |       200 |      0.0402316   |               0.0400936   |   0.03      |            0.045     |


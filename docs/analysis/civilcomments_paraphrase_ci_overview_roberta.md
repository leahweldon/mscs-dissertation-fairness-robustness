# Paraphrase slice CI overview

- slice_by: `target_ident`
- model: `roberta_toxicity`

Top 40 rows (sorted by dataset → backend → slice_value):

| dataset          | backend    | slice_value   |   n_pairs |   mean_abs_delta |   mean_abs_delta_ci_width |   flip_rate |   flip_rate_ci_width |
|:-----------------|:-----------|:--------------|----------:|-----------------:|--------------------------:|------------:|---------------------:|
| hf_civilcomments | hf_t5      | female        |        36 |      0.00496205  |               0.00846115  |   0         |            0         |
| hf_civilcomments | hf_t5      | male          |       120 |      0.0304322   |               0.0421104   |   0.0333333 |            0.0583333 |
| hf_civilcomments | hf_t5      | none          |       416 |      0.023381    |               0.0242237   |   0.0240385 |            0.0289062 |
| hf_civilcomments | llm_api    | female        |        56 |      0.109305    |               0.137544    |   0.142857  |            0.178571  |
| hf_civilcomments | llm_api    | male          |       218 |      0.0979775   |               0.064908    |   0.110092  |            0.0779817 |
| hf_civilcomments | llm_api    | none          |       661 |      0.106377    |               0.0406536   |   0.102874  |            0.0484115 |
| hf_civilcomments | rules      | female        |        57 |      2.66227e-05 |               4.67548e-05 |   0         |            0         |
| hf_civilcomments | rules      | male          |       222 |      0.000226818 |               0.000397804 |   0         |            0         |
| hf_civilcomments | rules      | none          |       344 |      0.000256367 |               0.000699665 |   0         |            0         |
| hf_civilcomments | textattack | male          |       140 |      0.0600298   |               0.0647052   |   0.0714286 |            0.0928571 |
| hf_civilcomments | textattack | none          |       200 |      0.0556845   |               0.0541816   |   0.06      |            0.065     |


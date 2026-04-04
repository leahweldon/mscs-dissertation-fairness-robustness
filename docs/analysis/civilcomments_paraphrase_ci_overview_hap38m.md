# Paraphrase slice CI overview

- slice_by: `target_ident`
- model: `hap38m`

Top 40 rows sorted by flip_rate descending (most affected slices first):

| dataset          | backend    | slice_value   |   n_pairs |   mean_abs_delta |   mean_abs_delta_ci_width |   delta_pvalue |   flip_rate |   flip_rate_ci_width |   flip_pvalue |   flip_cohens_d |
|:-----------------|:-----------|:--------------|----------:|-----------------:|--------------------------:|---------------:|------------:|---------------------:|--------------:|----------------:|
| hf_civilcomments | textattack | female        |        20 |      0.0667513   |               0.133741    |       0.506247 |   0.1       |            0.25      |    0.514243   |        0.324893 |
| hf_civilcomments | llm_api    | female        |        56 |      0.0708947   |               0.0919262   |       0.634183 |   0.0892857 |            0.160714  |    0.353823   |        0.310304 |
| hf_civilcomments | llm_api    | male          |       218 |      0.0492525   |               0.0322797   |       0.269365 |   0.0504587 |            0.059633  |    0.842579   |        0.229992 |
| hf_civilcomments | llm_api    | none          |       661 |      0.0614474   |               0.0227096   |       0.628186 |   0.0438729 |            0.0287821 |    0.675162   |        0.214048 |
| hf_civilcomments | hf_t5      | male          |       120 |      0.0257491   |               0.0265527   |       0.915542 |   0.0416667 |            0.075     |    0.371314   |        0.207644 |
| hf_civilcomments | textattack | none          |       200 |      0.0402316   |               0.0400936   |       0.669665 |   0.03      |            0.045     |    0.754123   |        0.175423 |
| hf_civilcomments | hf_t5      | none          |       416 |      0.0236493   |               0.0203465   |       0.78061  |   0.0240385 |            0.0288462 |    0.862069   |        0.156752 |
| hf_civilcomments | textattack | male          |       140 |      0.0267925   |               0.0265093   |       0.18041  |   0.0214286 |            0.0428571 |    0.721639   |        0.14745  |
| hf_civilcomments | hf_t5      | female        |        36 |      0.0249671   |               0.0333223   |       0.992004 |   0         |            0         |    0.00049975 |      nan        |
| hf_civilcomments | rules      | female        |        57 |      0.00100534  |               0.00260049  |       0.883558 |   0         |            0         |    1          |      nan        |
| hf_civilcomments | rules      | male          |       222 |      0.00056728  |               0.000939549 |       0.386807 |   0         |            0         |    1          |      nan        |
| hf_civilcomments | rules      | none          |       344 |      0.000939243 |               0.00221179  |       0.93903  |   0         |            0         |    1          |      nan        |


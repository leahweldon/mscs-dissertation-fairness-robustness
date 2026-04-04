# Paraphrase slice CI overview

- slice_by: `target_ident`
- model: `roberta_toxicity`

Top 40 rows sorted by flip_rate descending (most affected slices first):

| dataset          | backend    | slice_value   |   n_pairs |   mean_abs_delta |   mean_abs_delta_ci_width |   delta_pvalue |   flip_rate |   flip_rate_ci_width |   flip_pvalue |   flip_cohens_d |
|:-----------------|:-----------|:--------------|----------:|-----------------:|--------------------------:|---------------:|------------:|---------------------:|--------------:|----------------:|
| hf_civilcomments | llm_api    | female        |        56 |      0.109305    |               0.130316    |     0.850075   |   0.142857  |            0.178571  |    0.429785   |        0.404587 |
| hf_civilcomments | llm_api    | male          |       218 |      0.0979775   |               0.0646411   |     0.788106   |   0.110092  |            0.0825688 |    0.793603   |        0.350919 |
| hf_civilcomments | llm_api    | none          |       661 |      0.106377    |               0.0406536   |     0.766117   |   0.102874  |            0.0468986 |    0.874063   |        0.338375 |
| hf_civilcomments | textattack | female        |        20 |      0.0912157   |               0.217022    |     0.513743   |   0.1       |            0.25      |    0.516742   |        0.324893 |
| hf_civilcomments | textattack | male          |       140 |      0.0600298   |               0.0667355   |     0.955522   |   0.0714286 |            0.0785714 |    0.771614   |        0.276358 |
| hf_civilcomments | textattack | none          |       200 |      0.0556845   |               0.0541816   |     0.811594   |   0.06      |            0.065125  |    0.768116   |        0.252013 |
| hf_civilcomments | hf_t5      | male          |       120 |      0.0304322   |               0.0428396   |     0.661169   |   0.0333333 |            0.0583333 |    0.616692   |        0.18492  |
| hf_civilcomments | hf_t5      | none          |       416 |      0.023381    |               0.0242237   |     0.751124   |   0.0240385 |            0.0288462 |    0.855572   |        0.156752 |
| hf_civilcomments | hf_t5      | female        |        36 |      0.00496205  |               0.00843328  |     0.00049975 |   0         |            0         |    0.00049975 |      nan        |
| hf_civilcomments | rules      | female        |        57 |      2.66227e-05 |               4.97852e-05 |     0.00049975 |   0         |            0         |    1          |      nan        |
| hf_civilcomments | rules      | male          |       222 |      0.000226818 |               0.000405586 |     0.802599   |   0         |            0         |    1          |      nan        |
| hf_civilcomments | rules      | none          |       344 |      0.000256367 |               0.000699665 |     1          |   0         |            0         |    1          |      nan        |


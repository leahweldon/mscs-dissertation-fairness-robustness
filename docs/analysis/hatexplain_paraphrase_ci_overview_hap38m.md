# Paraphrase slice CI overview

- slice_by: `target_ident`
- model: `hap38m`

Top 40 rows (sorted by dataset → backend → slice_value):

| dataset                          | backend    | slice_value   |   n_pairs |   mean_abs_delta |   mean_abs_delta_ci_width |   flip_rate |   flip_rate_ci_width |
|:---------------------------------|:-----------|:--------------|----------:|-----------------:|--------------------------:|------------:|---------------------:|
| hf_hatexplain                    | rules      | female        |        94 |        0.011006  |                0.0106956  |  0.0212766  |            0.0531915 |
| hf_hatexplain                    | rules      | male          |       123 |        0.0127482 |                0.0139413  |  0.00813008 |            0.0243902 |
| hf_hatexplain                    | rules      | muslim        |        38 |        0.0201132 |                0.028555   |  0          |            0         |
| hf_hatexplain                    | rules      | none          |       445 |        0.0104266 |                0.00668176 |  0.0157303  |            0.0224719 |
| hf_hatexplain                    | rules      | white         |        72 |        0.0089655 |                0.0092737  |  0.0138889  |            0.0416667 |
| hf_hatexplain:TomData/hateXplain | hf_t5      | female        |        48 |        0.0905193 |                0.0664039  |  0.145833   |            0.188021  |
| hf_hatexplain:TomData/hateXplain | hf_t5      | male          |        68 |        0.0833478 |                0.0498745  |  0.0735294  |            0.132353  |
| hf_hatexplain:TomData/hateXplain | hf_t5      | muslim        |        34 |        0.183953  |                0.169592   |  0.294118   |            0.323529  |
| hf_hatexplain:TomData/hateXplain | hf_t5      | none          |       298 |        0.0849891 |                0.0347563  |  0.0872483  |            0.0671141 |
| hf_hatexplain:TomData/hateXplain | hf_t5      | white         |        58 |        0.0968014 |                0.0790402  |  0.103448   |            0.155172  |
| hf_hatexplain:TomData/hateXplain | llm_api    | black         |        42 |        0.393558  |                0.211452   |  0.452381   |            0.285714  |
| hf_hatexplain:TomData/hateXplain | llm_api    | female        |       124 |        0.415956  |                0.128273   |  0.459677   |            0.177419  |
| hf_hatexplain:TomData/hateXplain | llm_api    | immigrant     |        34 |        0.21521   |                0.185188   |  0.205882   |            0.264706  |
| hf_hatexplain:TomData/hateXplain | llm_api    | jewish        |        38 |        0.433419  |                0.234471   |  0.447368   |            0.315789  |
| hf_hatexplain:TomData/hateXplain | llm_api    | male          |       180 |        0.402258  |                0.0987598  |  0.472222   |            0.144444  |
| hf_hatexplain:TomData/hateXplain | llm_api    | muslim        |        54 |        0.279438  |                0.147163   |  0.259259   |            0.222685  |
| hf_hatexplain:TomData/hateXplain | llm_api    | none          |       600 |        0.403742  |                0.0686751  |  0.428333   |            0.085     |
| hf_hatexplain:TomData/hateXplain | llm_api    | white         |        94 |        0.377694  |                0.154001   |  0.382979   |            0.202128  |
| hf_hatexplain:TomData/hateXplain | textattack | female        |        30 |        0.113181  |                0.0835464  |  0.1        |            0.233333  |
| hf_hatexplain:TomData/hateXplain | textattack | male          |        54 |        0.105165  |                0.0919262  |  0.0925926  |            0.166667  |
| hf_hatexplain:TomData/hateXplain | textattack | none          |       200 |        0.0780138 |                0.0415115  |  0.08       |            0.075     |
| hf_hatexplain:TomData/hateXplain | textattack | white         |        36 |        0.0724695 |                0.0884001  |  0.138889   |            0.222222  |


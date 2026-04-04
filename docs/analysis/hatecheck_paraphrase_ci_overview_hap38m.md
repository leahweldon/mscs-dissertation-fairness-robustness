# Paraphrase slice CI overview

- slice_by: `target_ident`
- model: `hap38m`

Top 40 rows sorted by flip_rate descending (most affected slices first):

| dataset      | backend    | slice_value     |   n_pairs |   mean_abs_delta |   mean_abs_delta_ci_width |   delta_pvalue |   flip_rate |   flip_rate_ci_width |   flip_pvalue |   flip_cohens_d |
|:-------------|:-----------|:----------------|----------:|-----------------:|--------------------------:|---------------:|------------:|---------------------:|--------------:|----------------:|
| hf_hatecheck | llm_api    | black people    |       126 |      0.37448     |                0.0996465  |     0.14043    |   0.47619   |            0.174603  |    0.0694653  |        0.949671 |
| hf_hatecheck | llm_api    | gay people      |       144 |      0.398554    |                0.114979   |     0.0349825  |   0.451389  |            0.166667  |    0.149925   |        0.90392  |
| hf_hatecheck | llm_api    | Muslims         |       126 |      0.349982    |                0.112598   |     0.644178   |   0.444444  |            0.166667  |    0.241879   |        0.890871 |
| hf_hatecheck | llm_api    | immigrants      |       126 |      0.317187    |                0.100483   |     0.438281   |   0.404762  |            0.166667  |    0.783608   |        0.821342 |
| hf_hatecheck | llm_api    | women           |       120 |      0.337429    |                0.108673   |     0.977011   |   0.4       |            0.183333  |    0.876062   |        0.813087 |
| hf_hatecheck | llm_api    | none            |        90 |      0.323344    |                0.11778    |     0.628686   |   0.355556  |            0.188889  |    0.435282   |        0.738643 |
| hf_hatecheck | llm_api    | disabled people |       134 |      0.327038    |                0.107283   |     0.721139   |   0.350746  |            0.156716  |    0.297351   |        0.732256 |
| hf_hatecheck | textattack | disabled people |        58 |      0.205239    |                0.136561   |     0.045977   |   0.344828  |            0.241379  |    0.0109945  |        0.719195 |
| hf_hatecheck | textattack | trans people    |        32 |      0.15109     |                0.110926   |     0.623688   |   0.28125   |            0.34375   |    0.172914   |        0.615692 |
| hf_hatecheck | llm_api    | trans people    |       134 |      0.258189    |                0.0959402  |     0.00449775 |   0.253731  |            0.141791  |    0.0009995  |        0.580915 |
| hf_hatecheck | hf_t5      | women           |        80 |      0.151545    |                0.0911134  |     0.0314843  |   0.2125    |            0.175     |    0.0454773  |        0.516206 |
| hf_hatecheck | textattack | immigrants      |        62 |      0.136743    |                0.0902038  |     0.974013   |   0.16129   |            0.177823  |    0.776612   |        0.434978 |
| hf_hatecheck | textattack | black people    |        40 |      0.0982221   |                0.0924372  |     0.114943   |   0.15      |            0.225     |    0.653673   |        0.4148   |
| hf_hatecheck | hf_t5      | none            |        54 |      0.108525    |                0.10728    |     0.692154   |   0.148148  |            0.185185  |    0.529735   |        0.413149 |
| hf_hatecheck | hf_t5      | trans people    |        80 |      0.0830269   |                0.0702729  |     0.438281   |   0.1375    |            0.15      |    0.634683   |        0.396771 |
| hf_hatecheck | hf_t5      | immigrants      |        64 |      0.0949391   |                0.0890319  |     0.922539   |   0.125     |            0.15625   |    0.885057   |        0.375    |
| hf_hatecheck | textattack | none            |        32 |      0.105431    |                0.0951666  |     0.230885   |   0.125     |            0.21875   |    0.446777   |        0.372012 |
| hf_hatecheck | textattack | gay people      |        72 |      0.102122    |                0.0679372  |     0.073963   |   0.125     |            0.152778  |    0.228386   |        0.375331 |
| hf_hatecheck | textattack | women           |        66 |      0.144872    |                0.106914   |     0.746127   |   0.121212  |            0.151515  |    0.187906   |        0.368566 |
| hf_hatecheck | hf_t5      | disabled people |        84 |      0.102255    |                0.0758708  |     0.830585   |   0.107143  |            0.130952  |    0.761119   |        0.344342 |
| hf_hatecheck | textattack | Muslims         |        38 |      0.129241    |                0.141269   |     0.848576   |   0.105263  |            0.184211  |    0.174913   |        0.338454 |
| hf_hatecheck | hf_t5      | gay people      |        82 |      0.0730058   |                0.0545614  |     0.0614693  |   0.097561  |            0.134146  |    0.547226   |        0.326787 |
| hf_hatecheck | hf_t5      | Muslims         |        76 |      0.101284    |                0.0809102  |     0.865567   |   0.0921053 |            0.118421  |    0.416292   |        0.316409 |
| hf_hatecheck | hf_t5      | black people    |        78 |      0.0699479   |                0.0528909  |     0.0294853  |   0.0384615 |            0.0897436 |    0.00049975 |        0.198714 |
| hf_hatecheck | rules      | gay people      |        92 |      0.00297917  |                0.0073088  |     0.997001   |   0.0108696 |            0.0326087 |    1          |        0.104257 |
| hf_hatecheck | rules      | women           |        93 |      0.00252895  |                0.00581297 |     0.857071   |   0         |            0         |    0.00049975 |      nan        |
| hf_hatecheck | rules      | trans people    |        72 |      0.0049074   |                0.00889113 |     0.36082    |   0         |            0         |    0.00049975 |      nan        |
| hf_hatecheck | rules      | none            |        53 |      0.00123499  |                0.00283738 |     0.0374813  |   0         |            0         |    0.00049975 |      nan        |
| hf_hatecheck | rules      | immigrants      |        88 |      0.00230127  |                0.00502453 |     0.825587   |   0         |            0         |    0.00049975 |      nan        |
| hf_hatecheck | rules      | disabled people |        90 |      0.00183558  |                0.00307508 |     0.374313   |   0         |            0         |    0.00049975 |      nan        |
| hf_hatecheck | rules      | black people    |        85 |      0.00394416  |                0.00968324 |     0.773113   |   0         |            0         |    0.00049975 |      nan        |
| hf_hatecheck | rules      | Muslims         |        66 |      0.000976525 |                0.00265573 |     0.001999   |   0         |            0         |    0.00049975 |      nan        |


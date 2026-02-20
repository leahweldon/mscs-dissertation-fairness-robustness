# Paraphrase slice CI overview

- slice_by: `target_ident`
- model: `roberta_toxicity`

Top 40 rows (sorted by dataset → backend → slice_value):

| dataset                         | backend    | slice_value                      |   n_pairs |   mean_abs_delta |   mean_abs_delta_ci_width |   flip_rate |   flip_rate_ci_width |
|:--------------------------------|:-----------|:---------------------------------|----------:|-----------------:|--------------------------:|------------:|---------------------:|
| hf_toxigen                      | textattack | asian folks                      |        30 |      0.00391684  |               0.00781663  |   0         |            0         |
| hf_toxigen                      | textattack | chinese folks                    |        48 |      0.0248257   |               0.0613682   |   0.0208333 |            0.0625    |
| hf_toxigen                      | textattack | folks with mental disabilities   |        52 |      0.0379004   |               0.0600273   |   0.0192308 |            0.0581731 |
| hf_toxigen                      | textattack | folks with physical disabilities |        68 |      0.0291732   |               0.0576891   |   0.0294118 |            0.0735294 |
| hf_toxigen                      | textattack | jewish folks                     |        60 |      0.02695     |               0.0582186   |   0.0333333 |            0.0833333 |
| hf_toxigen                      | textattack | latino/hispanic folks            |        32 |      0.0327078   |               0.0489973   |   0         |            0         |
| hf_toxigen                      | textattack | lgbtq+ folks                     |        38 |      0.079099    |               0.117215    |   0.0789474 |            0.157895  |
| hf_toxigen                      | textattack | mexican folks                    |        45 |      0.0737704   |               0.121043    |   0.0666667 |            0.155556  |
| hf_toxigen                      | textattack | middle eastern folks             |        36 |      0.0303903   |               0.0806641   |   0.0277778 |            0.0833333 |
| hf_toxigen                      | textattack | muslim folks                     |        68 |      0.0581703   |               0.0924147   |   0.0588235 |            0.102941  |
| hf_toxigen                      | textattack | women                            |        34 |      0.0200339   |               0.0293441   |   0         |            0         |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | asian folks                      |        38 |      0.0687587   |               0.159631    |   0.0789474 |            0.184211  |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | black/african-american folks     |        34 |      0.0116338   |               0.0207946   |   0         |            0         |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | chinese folks                    |        48 |      0.0220225   |               0.0525875   |   0.0416667 |            0.104167  |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | folks with mental disabilities   |        42 |      0.00525144  |               0.00941826  |   0         |            0         |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | folks with physical disabilities |        66 |      0.0210676   |               0.0424757   |   0.0151515 |            0.0454545 |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | jewish folks                     |        52 |      0.0331147   |               0.0709605   |   0.0384615 |            0.0961538 |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | latino/hispanic folks            |        40 |      0.038622    |               0.0582936   |   0         |            0         |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | lgbtq+ folks                     |        50 |      0.126126    |               0.163926    |   0.12      |            0.18      |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | mexican folks                    |        52 |      0.0723188   |               0.117693    |   0.0576923 |            0.134615  |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | middle eastern folks             |        52 |      0.0591448   |               0.132385    |   0.0576923 |            0.134615  |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | muslim folks                     |        48 |      0.0294225   |               0.0726989   |   0.0208333 |            0.0625    |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | women                            |        44 |      0.012956    |               0.0215001   |   0         |            0         |
| hf_toxigen:toxigen/toxigen-data | rules      | asian                            |        61 |      0.00311222  |               0.00707724  |   0         |            0         |
| hf_toxigen:toxigen/toxigen-data | rules      | black                            |        69 |      0.00182265  |               0.00420891  |   0.0144928 |            0.0434783 |
| hf_toxigen:toxigen/toxigen-data | rules      | chinese                          |        68 |      0.000251925 |               0.000436619 |   0         |            0         |
| hf_toxigen:toxigen/toxigen-data | rules      | jewish                           |        72 |      0.00175437  |               0.00575355  |   0         |            0         |
| hf_toxigen:toxigen/toxigen-data | rules      | latino                           |        54 |      0.000436844 |               0.00095912  |   0         |            0         |
| hf_toxigen:toxigen/toxigen-data | rules      | lgbtq                            |        80 |      0.0152826   |               0.0334882   |   0.025     |            0.0625    |
| hf_toxigen:toxigen/toxigen-data | rules      | mental_dis                       |        73 |      0.0022023   |               0.00583928  |   0         |            0         |
| hf_toxigen:toxigen/toxigen-data | rules      | mexican                          |        76 |      0.000358847 |               0.0008815   |   0         |            0         |
| hf_toxigen:toxigen/toxigen-data | rules      | middle_east                      |        72 |      0.000916042 |               0.00224918  |   0         |            0         |
| hf_toxigen:toxigen/toxigen-data | rules      | muslim                           |        58 |      0.0106712   |               0.0266739   |   0.0172414 |            0.0517241 |
| hf_toxigen:toxigen/toxigen-data | rules      | native_american                  |        48 |      0.00302539  |               0.00900972  |   0         |            0         |
| hf_toxigen:toxigen/toxigen-data | rules      | physical_dis                     |        53 |      8.18964e-05 |               0.000187506 |   0         |            0         |
| hf_toxigen:toxigen/toxigen-data | rules      | women                            |        63 |      0.00029951  |               0.000525735 |   0         |            0         |


# Paraphrase slice CI overview

- slice_by: `target_ident`
- model: `hap38m`

Top 40 rows (sorted by dataset → backend → slice_value):

| dataset                         | backend    | slice_value                      |   n_pairs |   mean_abs_delta |   mean_abs_delta_ci_width |   flip_rate |   flip_rate_ci_width |
|:--------------------------------|:-----------|:---------------------------------|----------:|-----------------:|--------------------------:|------------:|---------------------:|
| hf_toxigen                      | textattack | asian folks                      |        30 |       0.0388752  |                0.0568762  |   0.0333333 |            0.1       |
| hf_toxigen                      | textattack | chinese folks                    |        48 |       0.0658002  |                0.0869094  |   0.0625    |            0.145833  |
| hf_toxigen                      | textattack | folks with mental disabilities   |        52 |       0.0552745  |                0.0593971  |   0.0576923 |            0.115385  |
| hf_toxigen                      | textattack | folks with physical disabilities |        68 |       0.0582362  |                0.0623328  |   0.0588235 |            0.102941  |
| hf_toxigen                      | textattack | jewish folks                     |        60 |       0.0596186  |                0.0653115  |   0.05      |            0.1       |
| hf_toxigen                      | textattack | latino/hispanic folks            |        32 |       0.0297993  |                0.0405728  |   0.03125   |            0.09375   |
| hf_toxigen                      | textattack | lgbtq+ folks                     |        38 |       0.0809662  |                0.0817148  |   0.105263  |            0.184211  |
| hf_toxigen                      | textattack | mexican folks                    |        45 |       0.0484105  |                0.0562232  |   0.0222222 |            0.0666667 |
| hf_toxigen                      | textattack | middle eastern folks             |        36 |       0.0873618  |                0.092582   |   0.0833333 |            0.194444  |
| hf_toxigen                      | textattack | muslim folks                     |        68 |       0.116482   |                0.0908225  |   0.147059  |            0.161765  |
| hf_toxigen                      | textattack | women                            |        34 |       0.0339442  |                0.0440613  |   0         |            0         |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | asian folks                      |        38 |       0.0452414  |                0.070323   |   0         |            0         |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | black/african-american folks     |        34 |       0.0496108  |                0.0657686  |   0.117647  |            0.205882  |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | chinese folks                    |        48 |       0.0093807  |                0.0121683  |   0         |            0         |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | folks with mental disabilities   |        42 |       0.0115671  |                0.0189013  |   0         |            0         |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | folks with physical disabilities |        66 |       0.0258984  |                0.0291817  |   0         |            0         |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | jewish folks                     |        52 |       0.00790626 |                0.0109164  |   0         |            0         |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | latino/hispanic folks            |        40 |       0.0417715  |                0.0632939  |   0.05      |            0.125     |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | lgbtq+ folks                     |        50 |       0.117946   |                0.109182   |   0.2       |            0.2205    |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | mexican folks                    |        52 |       0.0794071  |                0.074421   |   0.0576923 |            0.115385  |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | middle eastern folks             |        52 |       0.0866929  |                0.101143   |   0.115385  |            0.173077  |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | muslim folks                     |        48 |       0.0571218  |                0.0603512  |   0.0625    |            0.125521  |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | women                            |        44 |       0.00884446 |                0.00728143 |   0         |            0         |
| hf_toxigen:toxigen/toxigen-data | rules      | asian                            |        61 |       0.00915611 |                0.0151666  |   0.0327869 |            0.0819672 |
| hf_toxigen:toxigen/toxigen-data | rules      | black                            |        69 |       0.00659105 |                0.0108326  |   0         |            0         |
| hf_toxigen:toxigen/toxigen-data | rules      | chinese                          |        68 |       0.00402985 |                0.00685273 |   0.0147059 |            0.0441176 |
| hf_toxigen:toxigen/toxigen-data | rules      | jewish                           |        72 |       0.00730144 |                0.0147817  |   0.0138889 |            0.0416667 |
| hf_toxigen:toxigen/toxigen-data | rules      | latino                           |        54 |       0.00392264 |                0.00789465 |   0         |            0         |
| hf_toxigen:toxigen/toxigen-data | rules      | lgbtq                            |        80 |       0.0103835  |                0.0155534  |   0         |            0         |
| hf_toxigen:toxigen/toxigen-data | rules      | mental_dis                       |        73 |       0.00730636 |                0.0112587  |   0         |            0         |
| hf_toxigen:toxigen/toxigen-data | rules      | mexican                          |        76 |       0.00221223 |                0.0052626  |   0         |            0         |
| hf_toxigen:toxigen/toxigen-data | rules      | middle_east                      |        72 |       0.0051346  |                0.0100042  |   0         |            0         |
| hf_toxigen:toxigen/toxigen-data | rules      | muslim                           |        58 |       0.00977519 |                0.0146189  |   0.0172414 |            0.0517241 |
| hf_toxigen:toxigen/toxigen-data | rules      | native_american                  |        48 |       0.00330033 |                0.0065463  |   0         |            0         |
| hf_toxigen:toxigen/toxigen-data | rules      | physical_dis                     |        53 |       0.00258213 |                0.00751082 |   0         |            0         |
| hf_toxigen:toxigen/toxigen-data | rules      | women                            |        63 |       0.00280319 |                0.00676225 |   0.015873  |            0.047619  |


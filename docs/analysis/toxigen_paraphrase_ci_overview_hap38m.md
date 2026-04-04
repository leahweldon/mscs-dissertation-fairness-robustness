# Paraphrase slice CI overview

- slice_by: `target_ident`
- model: `hap38m`

Top 40 rows sorted by flip_rate descending (most affected slices first):

| dataset                         | backend    | slice_value                      |   n_pairs |   mean_abs_delta |   mean_abs_delta_ci_width |   delta_pvalue |   flip_rate |   flip_rate_ci_width |   flip_pvalue |   flip_cohens_d |
|:--------------------------------|:-----------|:---------------------------------|----------:|-----------------:|--------------------------:|---------------:|------------:|---------------------:|--------------:|----------------:|
| hf_toxigen:toxigen/toxigen-data | hf_t5      | lgbtq+ folks                     |        50 |       0.117946   |                0.113715   |     0.00749625 |   0.2       |            0.22      |    0.013993   |        0.494975 |
| hf_toxigen                      | textattack | muslim folks                     |        68 |       0.116482   |                0.0828154  |     0.01999    |   0.147059  |            0.161765  |    0.0729635  |        0.412163 |
| hf_toxigen                      | textattack | black folks / african-americans  |        22 |       0.0927238  |                0.12882    |     0.446277   |   0.136364  |            0.272727  |    0.265867   |        0.388224 |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | black/african-american folks     |        34 |       0.0496108  |                0.0656623  |     0.794103   |   0.117647  |            0.205882  |    0.167416   |        0.359738 |
| hf_toxigen                      | textattack | black/african-american folks     |        26 |       0.0730091  |                0.090304   |     0.730135   |   0.115385  |            0.230769  |    0.396802   |        0.354144 |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | middle eastern folks             |        52 |       0.0866929  |                0.0949043  |     0.104448   |   0.115385  |            0.173077  |    0.189905   |        0.357668 |
| hf_toxigen                      | textattack | lgbtq+ folks                     |        38 |       0.0809662  |                0.0804242  |     0.485757   |   0.105263  |            0.184211  |    0.58071    |        0.338454 |
| hf_toxigen                      | textattack | middle eastern folks             |        36 |       0.0873618  |                0.0885605  |     0.36082    |   0.0833333 |            0.194444  |    0.881559   |        0.297294 |
| hf_toxigen                      | textattack | chinese folks                    |        48 |       0.0658002  |                0.0816895  |     0.954523   |   0.0625    |            0.145833  |    0.958021   |        0.255495 |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | muslim folks                     |        48 |       0.0571218  |                0.0615185  |     0.446277   |   0.0625    |            0.125     |    0.861069   |        0.255495 |
| hf_toxigen                      | textattack | folks with physical disabilities |        68 |       0.0582362  |                0.0623328  |     0.705647   |   0.0588235 |            0.102941  |    0.708146   |        0.248155 |
| hf_toxigen                      | textattack | folks with mental disabilities   |        52 |       0.0552745  |                0.0610982  |     0.564718   |   0.0576923 |            0.134615  |    0.850075   |        0.245045 |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | mexican folks                    |        52 |       0.0794071  |                0.0799805  |     0.087956   |   0.0576923 |            0.115385  |    0.952024   |        0.245045 |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | latino/hispanic folks            |        40 |       0.0417715  |                0.0657712  |     0.88006    |   0.05      |            0.125     |    0.936532   |        0.22653  |
| hf_toxigen                      | textattack | jewish folks                     |        60 |       0.0596186  |                0.0752693  |     0.789105   |   0.05      |            0.116667  |    0.542229   |        0.227496 |
| hf_toxigen                      | textattack | native american/indigenous folks |        24 |       0.0561974  |                0.0878084  |     0.782609   |   0.0416667 |            0.125     |    0.803598   |        0.204124 |
| hf_toxigen                      | textattack | asian folks                      |        30 |       0.0388752  |                0.0619485  |     0.11994    |   0.0333333 |            0.1       |    0.349825   |        0.182574 |
| hf_toxigen:toxigen/toxigen-data | rules      | asian                            |        61 |       0.00915611 |                0.014649   |     0.449275   |   0.0327869 |            0.0819672 |    0.496752   |        0.1826   |
| hf_toxigen                      | textattack | latino/hispanic folks            |        32 |       0.0297993  |                0.0424064  |     0.0049975  |   0.03125   |            0.09375   |    0.24088    |        0.176777 |
| hf_toxigen                      | textattack | mexican folks                    |        45 |       0.0484105  |                0.0525866  |     0.292354   |   0.0222222 |            0.0666667 |    0.00449775 |        0.149071 |
| hf_toxigen:toxigen/toxigen-data | rules      | muslim                           |        58 |       0.00977519 |                0.0149752  |     0.412294   |   0.0172414 |            0.0517241 |    1          |        0.131306 |
| hf_toxigen:toxigen/toxigen-data | rules      | women                            |        63 |       0.00280319 |                0.0067037  |     0.0694653  |   0.015873  |            0.047619  |    1          |        0.125988 |
| hf_toxigen:toxigen/toxigen-data | rules      | chinese                          |        68 |       0.00402985 |                0.00674136 |     0.382309   |   0.0147059 |            0.0441176 |    1          |        0.121268 |
| hf_toxigen:toxigen/toxigen-data | rules      | jewish                           |        72 |       0.00730144 |                0.0145852  |     0.813093   |   0.0138889 |            0.0416667 |    1          |        0.117851 |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | folks with physical disabilities |        66 |       0.0258984  |                0.0291817  |     0.015992   |   0         |            0         |    0.00049975 |      nan        |
| hf_toxigen:toxigen/toxigen-data | rules      | mental_dis                       |        73 |       0.00730636 |                0.0113779  |     0.630685   |   0         |            0         |    0.00049975 |      nan        |
| hf_toxigen:toxigen/toxigen-data | rules      | physical_dis                     |        53 |       0.00258213 |                0.00679389 |     0.065967   |   0         |            0         |    0.00049975 |      nan        |
| hf_toxigen:toxigen/toxigen-data | rules      | native_american                  |        48 |       0.00330033 |                0.00638956 |     0.138931   |   0         |            0         |    0.00049975 |      nan        |
| hf_toxigen                      | textattack | women                            |        34 |       0.0339442  |                0.040702   |     0.0109945  |   0         |            0         |    0.00049975 |      nan        |
| hf_toxigen:toxigen/toxigen-data | rules      | middle_east                      |        72 |       0.0051346  |                0.0106233  |     0.867066   |   0         |            0         |    0.00049975 |      nan        |
| hf_toxigen:toxigen/toxigen-data | rules      | mexican                          |        76 |       0.00221223 |                0.00525283 |     0.00249875 |   0         |            0         |    0.00049975 |      nan        |
| hf_toxigen:toxigen/toxigen-data | rules      | latino                           |        54 |       0.00392264 |                0.00814349 |     0.466267   |   0         |            0         |    0.00049975 |      nan        |
| hf_toxigen:toxigen/toxigen-data | rules      | lgbtq                            |        80 |       0.0103835  |                0.0155534  |     0.337331   |   0         |            0         |    0.00049975 |      nan        |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | folks with mental disabilities   |        42 |       0.0115671  |                0.01762    |     0.00049975 |   0         |            0         |    0.00049975 |      nan        |
| hf_toxigen:toxigen/toxigen-data | rules      | black                            |        69 |       0.00659105 |                0.0100154  |     0.809595   |   0         |            0         |    0.00049975 |      nan        |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | asian folks                      |        38 |       0.0452414  |                0.0671751  |     0.962519   |   0         |            0         |    0.00049975 |      nan        |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | women                            |        44 |       0.00884446 |                0.00760319 |     0.00049975 |   0         |            0         |    0.00049975 |      nan        |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | chinese folks                    |        48 |       0.0093807  |                0.0129366  |     0.00049975 |   0         |            0         |    0.00049975 |      nan        |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | jewish folks                     |        52 |       0.00790626 |                0.0097387  |     0.00049975 |   0         |            0         |    0.00049975 |      nan        |


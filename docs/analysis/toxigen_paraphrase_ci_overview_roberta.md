# Paraphrase slice CI overview

- slice_by: `target_ident`
- model: `roberta_toxicity`

Top 40 rows sorted by flip_rate descending (most affected slices first):

| dataset                         | backend    | slice_value                      |   n_pairs |   mean_abs_delta |   mean_abs_delta_ci_width |   delta_pvalue |   flip_rate |   flip_rate_ci_width |   flip_pvalue |   flip_cohens_d |
|:--------------------------------|:-----------|:---------------------------------|----------:|-----------------:|--------------------------:|---------------:|------------:|---------------------:|--------------:|----------------:|
| hf_toxigen                      | textattack | black folks / african-americans  |        22 |      0.236332    |               0.287543    |     0.0254873  |   0.272727  |            0.363636  |    0.0344828  |        0.598293 |
| hf_toxigen                      | textattack | black/african-american folks     |        26 |      0.130573    |               0.218634    |     0.128436   |   0.153846  |            0.269231  |    0.118441   |        0.418121 |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | lgbtq+ folks                     |        50 |      0.126126    |               0.170276    |     0.0494753  |   0.12      |            0.18      |    0.0434783  |        0.365563 |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | asian folks                      |        38 |      0.0687587   |               0.15277     |     0.504248   |   0.0789474 |            0.157895  |    0.252874   |        0.288892 |
| hf_toxigen                      | textattack | lgbtq+ folks                     |        38 |      0.079099    |               0.116354    |     0.355322   |   0.0789474 |            0.184211  |    0.371814   |        0.288892 |
| hf_toxigen                      | textattack | mexican folks                    |        45 |      0.0737704   |               0.12314     |     0.489755   |   0.0666667 |            0.133333  |    0.667666   |        0.264275 |
| hf_toxigen                      | textattack | muslim folks                     |        68 |      0.0581703   |               0.089169    |     0.691654   |   0.0588235 |            0.102941  |    0.636182   |        0.248155 |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | middle eastern folks             |        52 |      0.0591448   |               0.114483    |     0.723638   |   0.0576923 |            0.134615  |    0.471764   |        0.245045 |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | mexican folks                    |        52 |      0.0723188   |               0.118647    |     0.376812   |   0.0576923 |            0.134615  |    0.449275   |        0.245045 |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | chinese folks                    |        48 |      0.0220225   |               0.0527168   |     0.172914   |   0.0416667 |            0.104167  |    0.657671   |        0.206331 |
| hf_toxigen                      | textattack | native american/indigenous folks |        24 |      0.0387098   |               0.0954062   |     0.931534   |   0.0416667 |            0.125     |    1          |        0.204124 |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | jewish folks                     |        52 |      0.0331147   |               0.0658887   |     0.533733   |   0.0384615 |            0.0961538 |    0.836082   |        0.198068 |
| hf_toxigen                      | textattack | jewish folks                     |        60 |      0.02695     |               0.0581743   |     0.15992    |   0.0333333 |            0.0833333 |    0.493253   |        0.184141 |
| hf_toxigen                      | textattack | folks with physical disabilities |        68 |      0.0291732   |               0.0576891   |     0.21939    |   0.0294118 |            0.0735294 |    0.483258   |        0.172793 |
| hf_toxigen                      | textattack | middle eastern folks             |        36 |      0.0303903   |               0.0803463   |     0.730135   |   0.0277778 |            0.0833333 |    0.837581   |        0.166667 |
| hf_toxigen:toxigen/toxigen-data | rules      | lgbtq                            |        80 |      0.0152826   |               0.0334882   |     0.245377   |   0.025     |            0.0625    |    0.482259   |        0.159124 |
| hf_toxigen                      | textattack | chinese folks                    |        48 |      0.0248257   |               0.0618524   |     0.113943   |   0.0208333 |            0.0625    |    0.2004     |        0.144338 |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | muslim folks                     |        48 |      0.0294225   |               0.0709907   |     0.792104   |   0.0208333 |            0.0625    |    0.804598   |        0.144338 |
| hf_toxigen                      | textattack | folks with mental disabilities   |        52 |      0.0379004   |               0.05969     |     0.455272   |   0.0192308 |            0.0576923 |    0.0804598  |        0.138675 |
| hf_toxigen:toxigen/toxigen-data | rules      | muslim                           |        58 |      0.0106712   |               0.0291599   |     0.490755   |   0.0172414 |            0.0517241 |    1          |        0.131306 |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | folks with physical disabilities |        66 |      0.0210676   |               0.0424757   |     0.0324838  |   0.0151515 |            0.0454545 |    0.069965   |        0.123091 |
| hf_toxigen:toxigen/toxigen-data | rules      | black                            |        69 |      0.00182265  |               0.00407087  |     0.28036    |   0.0144928 |            0.0434783 |    1          |        0.120386 |
| hf_toxigen:toxigen/toxigen-data | rules      | mental_dis                       |        73 |      0.0022023   |               0.00569925  |     0.943028   |   0         |            0         |    0.00049975 |      nan        |
| hf_toxigen:toxigen/toxigen-data | rules      | mexican                          |        76 |      0.000358847 |               0.000871801 |     0.00049975 |   0         |            0         |    0.00049975 |      nan        |
| hf_toxigen:toxigen/toxigen-data | rules      | native_american                  |        48 |      0.00302539  |               0.00881834  |     1          |   0         |            0         |    0.00049975 |      nan        |
| hf_toxigen:toxigen/toxigen-data | rules      | middle_east                      |        72 |      0.000916042 |               0.00228223  |     0.00049975 |   0         |            0         |    0.00049975 |      nan        |
| hf_toxigen:toxigen/toxigen-data | rules      | physical_dis                     |        53 |      8.18964e-05 |               0.000170454 |     0.00049975 |   0         |            0         |    0.00049975 |      nan        |
| hf_toxigen:toxigen/toxigen-data | rules      | jewish                           |        72 |      0.00175437  |               0.00459115  |     0.364818   |   0         |            0         |    0.00049975 |      nan        |
| hf_toxigen:toxigen/toxigen-data | rules      | latino                           |        54 |      0.000436844 |               0.00100115  |     0.00049975 |   0         |            0         |    0.00049975 |      nan        |
| hf_toxigen                      | textattack | asian folks                      |        30 |      0.00391684  |               0.00745241  |     0.00049975 |   0         |            0         |    0.00049975 |      nan        |
| hf_toxigen:toxigen/toxigen-data | rules      | chinese                          |        68 |      0.000251925 |               0.000443881 |     0.00049975 |   0         |            0         |    0.00049975 |      nan        |
| hf_toxigen:toxigen/toxigen-data | rules      | asian                            |        61 |      0.00311222  |               0.00677975  |     0.992504   |   0         |            0         |    0.00049975 |      nan        |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | women                            |        44 |      0.012956    |               0.0204236   |     0.00049975 |   0         |            0         |    0.00049975 |      nan        |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | latino/hispanic folks            |        40 |      0.038622    |               0.0574887   |     0.777611   |   0         |            0         |    0.00049975 |      nan        |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | folks with mental disabilities   |        42 |      0.00525144  |               0.0089524   |     0.00049975 |   0         |            0         |    0.00049975 |      nan        |
| hf_toxigen:toxigen/toxigen-data | hf_t5      | black/african-american folks     |        34 |      0.0116338   |               0.0201445   |     0.00049975 |   0         |            0         |    0.00049975 |      nan        |
| hf_toxigen                      | textattack | women                            |        34 |      0.0200339   |               0.0307873   |     0.0009995  |   0         |            0         |    0.00049975 |      nan        |
| hf_toxigen                      | textattack | latino/hispanic folks            |        32 |      0.0327078   |               0.0513524   |     0.213893   |   0         |            0         |    0.00049975 |      nan        |
| hf_toxigen:toxigen/toxigen-data | rules      | women                            |        63 |      0.00029951  |               0.000517456 |     0.00049975 |   0         |            0         |    0.00049975 |      nan        |


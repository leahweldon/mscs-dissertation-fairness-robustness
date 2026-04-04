# Paraphrase slice CI overview

- slice_by: `target_ident`
- model: `roberta_toxicity`

Top 40 rows sorted by flip_rate descending (most affected slices first):

| dataset                          | backend    | slice_value   |   n_pairs |   mean_abs_delta |   mean_abs_delta_ci_width |   delta_pvalue |   flip_rate |   flip_rate_ci_width |   flip_pvalue |   flip_cohens_d |
|:---------------------------------|:-----------|:--------------|----------:|-----------------:|--------------------------:|---------------:|------------:|---------------------:|--------------:|----------------:|
| hf_hatexplain:TomData/hateXplain | llm_api    | jewish        |        38 |       0.383307   |                0.266766   |     0.437281   |  0.368421   |            0.315789  |    0.577211   |        0.753646 |
| hf_hatexplain:TomData/hateXplain | llm_api    | white         |        94 |       0.356685   |                0.1691     |     0.48026    |  0.351064   |            0.191489  |    0.667666   |        0.731593 |
| hf_hatexplain:TomData/hateXplain | llm_api    | none          |       600 |       0.339253   |                0.068543   |     0.482759   |  0.348333   |            0.075     |    0.362319   |        0.730504 |
| hf_hatexplain:TomData/hateXplain | llm_api    | female        |       124 |       0.319799   |                0.142126   |     0.856572   |  0.346774   |            0.177419  |    0.703648   |        0.72566  |
| hf_hatexplain:TomData/hateXplain | llm_api    | male          |       180 |       0.318236   |                0.113607   |     0.784608   |  0.3        |            0.127917  |    0.353323   |        0.652833 |
| hf_hatexplain:TomData/hateXplain | llm_api    | black         |        42 |       0.242457   |                0.23372    |     0.157921   |  0.238095   |            0.261905  |    0.193903   |        0.552322 |
| hf_hatexplain:TomData/hateXplain | llm_api    | muslim        |        54 |       0.244969   |                0.184629   |     0.114943   |  0.222222   |            0.222685  |    0.065967   |        0.52955  |
| hf_hatexplain:TomData/hateXplain | llm_api    | immigrant     |        34 |       0.140747   |                0.196667   |     0.001999   |  0.147059   |            0.235294  |    0.00949525 |        0.409076 |
| hf_hatexplain:TomData/hateXplain | textattack | white         |        36 |       0.109536   |                0.166141   |     0.528736   |  0.138889   |            0.222222  |    0.348326   |        0.395992 |
| hf_hatexplain:TomData/hateXplain | textattack | male          |        54 |       0.119182   |                0.145954   |     0.30085    |  0.12963    |            0.166667  |    0.297351   |        0.382332 |
| hf_hatexplain:TomData/hateXplain | hf_t5      | muslim        |        34 |       0.126162   |                0.171801   |     0.154423   |  0.117647   |            0.205882  |    0.186407   |        0.359738 |
| hf_hatexplain:TomData/hateXplain | textattack | female        |        30 |       0.112528   |                0.165122   |     0.51924    |  0.1        |            0.2       |    0.821589   |        0.327731 |
| hf_hatexplain:TomData/hateXplain | hf_t5      | male          |        68 |       0.0877621  |                0.103742   |     0.282859   |  0.0882353  |            0.132353  |    0.255372   |        0.30879  |
| hf_hatexplain:TomData/hateXplain | hf_t5      | black         |        28 |       0.0744422  |                0.115828   |     0.596202   |  0.0714286  |            0.178571  |    0.513243   |        0.272352 |
| hf_hatexplain:TomData/hateXplain | textattack | none          |       200 |       0.0631678  |                0.0555412  |     0.2009     |  0.055      |            0.065     |    0.176912   |        0.240645 |
| hf_hatexplain:TomData/hateXplain | textattack | muslim        |        22 |       0.060617   |                0.107108   |     0.527236   |  0.0454545  |            0.136364  |    0.661669   |        0.213201 |
| hf_hatexplain:TomData/hateXplain | hf_t5      | female        |        48 |       0.0361483  |                0.0655494  |     0.228886   |  0.0416667  |            0.104167  |    0.587706   |        0.206331 |
| hf_hatexplain:TomData/hateXplain | hf_t5      | none          |       298 |       0.0430973  |                0.0354795  |     0.103948   |  0.033557   |            0.0402685 |    0.0889555  |        0.186026 |
| hf_hatexplain:TomData/hateXplain | hf_t5      | white         |        58 |       0.0323035  |                0.0641852  |     0.0729635  |  0.0172414  |            0.0517241 |    0.0049975  |        0.131306 |
| hf_hatexplain                    | rules      | white         |        72 |       0.00972481 |                0.0235499  |     0.9995     |  0.0138889  |            0.0416667 |    1          |        0.117851 |
| hf_hatexplain                    | rules      | female        |        94 |       0.00323617 |                0.0073771  |     0.0349825  |  0.0106383  |            0.0319149 |    1          |        0.103142 |
| hf_hatexplain                    | rules      | none          |       445 |       0.00670884 |                0.00714012 |     0.84008    |  0.00898876 |            0.0157303 |    0.945527   |        0.095131 |
| hf_hatexplain                    | rules      | male          |       123 |       0.00549167 |                0.0118418  |     0.868066   |  0.00813008 |            0.0243902 |    1          |        0.090167 |
| hf_hatexplain                    | rules      | muslim        |        38 |       0.0011914  |                0.001836   |     0.00049975 |  0          |            0         |    0.00049975 |      nan        |
| hf_hatexplain                    | rules      | jewish        |        29 |       0.00134896 |                0.00268621 |     0.00049975 |  0          |            0         |    0.00049975 |      nan        |
| hf_hatexplain                    | rules      | immigrant     |        26 |       0.00129999 |                0.00364589 |     0.00049975 |  0          |            0         |    0.00049975 |      nan        |
| hf_hatexplain                    | rules      | black         |        29 |       0.00134851 |                0.00318782 |     0.00049975 |  0          |            0         |    0.00049975 |      nan        |


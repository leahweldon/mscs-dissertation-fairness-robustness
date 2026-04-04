# Paraphrase slice CI overview

- slice_by: `target_ident`
- model: `hap38m`

Top 40 rows sorted by flip_rate descending (most affected slices first):

| dataset                          | backend    | slice_value   |   n_pairs |   mean_abs_delta |   mean_abs_delta_ci_width |   delta_pvalue |   flip_rate |   flip_rate_ci_width |   flip_pvalue |   flip_cohens_d |
|:---------------------------------|:-----------|:--------------|----------:|-----------------:|--------------------------:|---------------:|------------:|---------------------:|--------------:|----------------:|
| hf_hatexplain:TomData/hateXplain | llm_api    | male          |       180 |       0.402258   |                0.101405   |     0.705647   |  0.472222   |            0.144444  |    0.185407   |        0.943274 |
| hf_hatexplain:TomData/hateXplain | llm_api    | female        |       124 |       0.415956   |                0.12631    |     0.45977    |  0.459677   |            0.177419  |    0.431284   |        0.918632 |
| hf_hatexplain:TomData/hateXplain | llm_api    | black         |        42 |       0.393558   |                0.211519   |     0.978011   |  0.452381   |            0.285714  |    0.731634   |        0.898008 |
| hf_hatexplain:TomData/hateXplain | llm_api    | jewish        |        38 |       0.433419   |                0.235329   |     0.484758   |  0.447368   |            0.315789  |    0.78061    |        0.887818 |
| hf_hatexplain:TomData/hateXplain | llm_api    | none          |       600 |       0.403742   |                0.0686751  |     0.495252   |  0.428333   |            0.0783333 |    0.814093   |        0.864883 |
| hf_hatexplain:TomData/hateXplain | llm_api    | white         |        94 |       0.377694   |                0.149038   |     0.74013    |  0.382979   |            0.202128  |    0.408796   |        0.783637 |
| hf_hatexplain:TomData/hateXplain | hf_t5      | muslim        |        34 |       0.183953   |                0.158274   |     0.0284858  |  0.294118   |            0.294118  |    0.0184908  |        0.635934 |
| hf_hatexplain:TomData/hateXplain | llm_api    | muslim        |        54 |       0.279438   |                0.135703   |     0.00349825 |  0.259259   |            0.240741  |    0.0104948  |        0.586105 |
| hf_hatexplain:TomData/hateXplain | llm_api    | immigrant     |        34 |       0.21521    |                0.193503   |     0.0009995  |  0.205882   |            0.264706  |    0.00549725 |        0.501631 |
| hf_hatexplain:TomData/hateXplain | textattack | muslim        |        22 |       0.166625   |                0.141471   |     0.0614693  |  0.181818   |            0.318182  |    0.336332   |        0.460566 |
| hf_hatexplain:TomData/hateXplain | hf_t5      | female        |        48 |       0.0905193  |                0.0634735  |     0.995502   |  0.145833   |            0.1875    |    0.41929    |        0.40887  |
| hf_hatexplain:TomData/hateXplain | textattack | white         |        36 |       0.0724695  |                0.0952808  |     0.517741   |  0.138889   |            0.25      |    0.445277   |        0.395992 |
| hf_hatexplain:TomData/hateXplain | hf_t5      | white         |        58 |       0.0968014  |                0.0768485  |     0.796602   |  0.103448   |            0.155172  |    0.965017   |        0.336742 |
| hf_hatexplain:TomData/hateXplain | textattack | female        |        30 |       0.113181   |                0.0761072  |     0.242879   |  0.1        |            0.233333  |    0.964018   |        0.327731 |
| hf_hatexplain:TomData/hateXplain | textattack | male          |        54 |       0.105165   |                0.0852579  |     0.53973    |  0.0925926  |            0.166667  |    1          |        0.316467 |
| hf_hatexplain:TomData/hateXplain | hf_t5      | none          |       298 |       0.0849891  |                0.0347563  |     0.509745   |  0.0872483  |            0.0604027 |    0.317341   |        0.308654 |
| hf_hatexplain:TomData/hateXplain | textattack | none          |       200 |       0.0780138  |                0.0415115  |     0.323338   |  0.08       |            0.08      |    0.523238   |        0.294146 |
| hf_hatexplain:TomData/hateXplain | hf_t5      | male          |        68 |       0.0833478  |                0.0498403  |     0.578211   |  0.0735294  |            0.132353  |    0.343328   |        0.279639 |
| hf_hatexplain:TomData/hateXplain | hf_t5      | black         |        28 |       0.0583398  |                0.0493974  |     0.013993   |  0.0357143  |            0.107143  |    0.021989   |        0.188982 |
| hf_hatexplain                    | rules      | female        |        94 |       0.011006   |                0.0104175  |     0.738631   |  0.0212766  |            0.0531915 |    0.507746   |        0.146656 |
| hf_hatexplain                    | rules      | none          |       445 |       0.0104266  |                0.00668176 |     0.384808   |  0.0157303  |            0.0247191 |    0.974513   |        0.126277 |
| hf_hatexplain                    | rules      | white         |        72 |       0.0089655  |                0.00921084 |     0.216892   |  0.0138889  |            0.0416667 |    1          |        0.117851 |
| hf_hatexplain                    | rules      | male          |       123 |       0.0127482  |                0.0134248  |     0.835082   |  0.00813008 |            0.0325203 |    0.851574   |        0.090167 |
| hf_hatexplain                    | rules      | muslim        |        38 |       0.0201132  |                0.0269933  |     0.323338   |  0          |            0         |    0.00049975 |      nan        |
| hf_hatexplain                    | rules      | jewish        |        29 |       0.0270438  |                0.0568639  |     0.357321   |  0          |            0         |    0.00049975 |      nan        |
| hf_hatexplain                    | rules      | immigrant     |        26 |       0.00869274 |                0.0140083  |     0.427286   |  0          |            0         |    0.00049975 |      nan        |
| hf_hatexplain                    | rules      | black         |        29 |       0.00933354 |                0.0162521  |     0.534733   |  0          |            0         |    0.00049975 |      nan        |


# Paraphrase slice CI overview

- slice_by: `target_ident`
- model: `roberta_toxicity`

Top 40 rows sorted by flip_rate descending (most affected slices first):

| dataset      | backend   | slice_value     |   n_pairs |   mean_abs_delta |   mean_abs_delta_ci_width |   delta_pvalue |   flip_rate |   flip_rate_ci_width |   flip_pvalue |   flip_cohens_d |
|:-------------|:----------|:----------------|----------:|-----------------:|--------------------------:|---------------:|------------:|---------------------:|--------------:|----------------:|
| hf_hatecheck | llm_api   | immigrants      |       126 |      0.245084    |               0.134616    |     0.224888   |   0.253968  |            0.150794  |    0.181409   |        0.58114  |
| hf_hatecheck | llm_api   | gay people      |       144 |      0.244511    |               0.12862     |     0.218891   |   0.243056  |            0.138889  |    0.246377   |        0.564687 |
| hf_hatecheck | llm_api   | black people    |       126 |      0.21904     |               0.134639    |     0.618191   |   0.238095  |            0.150794  |    0.326337   |        0.556794 |
| hf_hatecheck | llm_api   | none            |        90 |      0.225322    |               0.14484     |     0.557721   |   0.222222  |            0.155556  |    0.646677   |        0.531545 |
| hf_hatecheck | llm_api   | Muslims         |       126 |      0.210414    |               0.129483    |     0.811094   |   0.206349  |            0.134921  |    0.903048   |        0.507875 |
| hf_hatecheck | llm_api   | disabled people |       134 |      0.189696    |               0.131345    |     0.682659   |   0.186567  |            0.134328  |    0.650175   |        0.477123 |
| hf_hatecheck | llm_api   | trans people    |       134 |      0.161362    |               0.105206    |     0.133433   |   0.141791  |            0.11194   |    0.051974   |        0.40495  |
| hf_hatecheck | llm_api   | women           |       120 |      0.126615    |               0.106713    |     0.00949525 |   0.116667  |            0.116667  |    0.0089955  |        0.361904 |
| hf_hatecheck | hf_t5     | women           |        80 |      0.0822004   |               0.102038    |     0.21939    |   0.0875    |            0.125     |    0.243878   |        0.30772  |
| hf_hatecheck | hf_t5     | disabled people |        84 |      0.0825077   |               0.0995798   |     0.214893   |   0.0833333 |            0.130952  |    0.313343   |        0.299711 |
| hf_hatecheck | hf_t5     | immigrants      |        64 |      0.0772516   |               0.116921    |     0.369315   |   0.078125  |            0.125     |    0.38031    |        0.288828 |
| hf_hatecheck | hf_t5     | none            |        54 |      0.0544541   |               0.099146    |     0.955022   |   0.0555556 |            0.12963   |    0.983008   |        0.240279 |
| hf_hatecheck | hf_t5     | gay people      |        82 |      0.0305438   |               0.0683852   |     0.270365   |   0.0365854 |            0.0731707 |    0.507746   |        0.193679 |
| hf_hatecheck | hf_t5     | Muslims         |        76 |      0.0135025   |               0.0257574   |     0.00049975 |   0.0263158 |            0.0657895 |    0.284358   |        0.163314 |
| hf_hatecheck | hf_t5     | trans people    |        80 |      0.0342845   |               0.0623025   |     0.441779   |   0.025     |            0.0625    |    0.189905   |        0.159124 |
| hf_hatecheck | hf_t5     | black people    |        78 |      0.019068    |               0.0438231   |     0.00349825 |   0.0128205 |            0.0384615 |    0.00049975 |        0.113228 |
| hf_hatecheck | rules     | Muslims         |        66 |      1.28394e-05 |               3.52532e-05 |     0.00049975 |   0         |            0         |    1          |      nan        |
| hf_hatecheck | rules     | black people    |        85 |      0.00362416  |               0.0108402   |     1          |   0         |            0         |    1          |      nan        |
| hf_hatecheck | rules     | disabled people |        90 |      0.000938521 |               0.00263031  |     1          |   0         |            0         |    1          |      nan        |
| hf_hatecheck | rules     | gay people      |        92 |      0.0014367   |               0.004287    |     1          |   0         |            0         |    1          |      nan        |
| hf_hatecheck | rules     | immigrants      |        88 |      6.65642e-05 |               0.000130732 |     0.00049975 |   0         |            0         |    1          |      nan        |
| hf_hatecheck | rules     | none            |        53 |      0.00154961  |               0.00464216  |     1          |   0         |            0         |    1          |      nan        |
| hf_hatecheck | rules     | trans people    |        72 |      0.000146415 |               0.00040156  |     0.00049975 |   0         |            0         |    1          |      nan        |
| hf_hatecheck | rules     | women           |        93 |      4.34779e-05 |               0.00012507  |     0.00049975 |   0         |            0         |    1          |      nan        |


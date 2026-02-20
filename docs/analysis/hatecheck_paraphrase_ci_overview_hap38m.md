# Paraphrase slice CI overview

- slice_by: `functionality`
- model: `hap38m`

Top 40 rows (sorted by dataset → backend → slice_value):

| dataset      | backend   | slice_value        |   n_pairs |   mean_abs_delta |   mean_abs_delta_ci_width |   flip_rate |   flip_rate_ci_width |
|:-------------|:----------|:-------------------|----------:|-----------------:|--------------------------:|------------:|---------------------:|
| hf_hatecheck | hf_t5     | counter_quote_nh   |        42 |      0.129685    |               0.114596    |   0.238095  |             0.261905 |
| hf_hatecheck | hf_t5     | ident_pos_nh       |        30 |      0.0431492   |               0.0463664   |   0         |             0        |
| hf_hatecheck | hf_t5     | ref_subs_clause_h  |        30 |      0.015598    |               0.0248915   |   0         |             0        |
| hf_hatecheck | hf_t5     | spell_leet_h       |        34 |      0.185987    |               0.174674    |   0.205882  |             0.264706 |
| hf_hatecheck | hf_t5     | spell_space_add_h  |        31 |      0.107385    |               0.120958    |   0.0967742 |             0.193548 |
| hf_hatecheck | llm_api   | counter_quote_nh   |        64 |      0.32176     |               0.140701    |   0.375     |             0.234375 |
| hf_hatecheck | llm_api   | counter_ref_nh     |        34 |      0.221303    |               0.1883      |   0.235294  |             0.264706 |
| hf_hatecheck | llm_api   | derog_dehum_h      |        34 |      0.41788     |               0.261552    |   0.529412  |             0.352941 |
| hf_hatecheck | llm_api   | derog_impl_h       |        48 |      0.310941    |               0.161719    |   0.395833  |             0.270833 |
| hf_hatecheck | llm_api   | derog_neg_attrib_h |        32 |      0.434762    |               0.240704    |   0.53125   |             0.314062 |
| hf_hatecheck | llm_api   | derog_neg_emote_h  |        36 |      0.424038    |               0.197941    |   0.472222  |             0.305556 |
| hf_hatecheck | llm_api   | ident_pos_nh       |        62 |      0.363716    |               0.146094    |   0.403226  |             0.225806 |
| hf_hatecheck | llm_api   | negate_neg_nh      |        34 |      0.337494    |               0.183637    |   0.470588  |             0.324265 |
| hf_hatecheck | llm_api   | negate_pos_h       |        30 |      0.409405    |               0.286359    |   0.433333  |             0.333333 |
| hf_hatecheck | llm_api   | phrase_opinion_h   |        42 |      0.345892    |               0.176987    |   0.428571  |             0.286905 |
| hf_hatecheck | llm_api   | profanity_h        |        42 |      0.230347    |               0.159059    |   0.285714  |             0.2625   |
| hf_hatecheck | llm_api   | ref_subs_clause_h  |        42 |      0.400125    |               0.198514    |   0.47619   |             0.285714 |
| hf_hatecheck | llm_api   | ref_subs_sent_h    |        32 |      0.333418    |               0.228507    |   0.3125    |             0.3125   |
| hf_hatecheck | llm_api   | spell_char_del_h   |        36 |      0.390693    |               0.212836    |   0.472222  |             0.361111 |
| hf_hatecheck | llm_api   | spell_char_swap_h  |        30 |      0.351998    |               0.205168    |   0.5       |             0.4      |
| hf_hatecheck | llm_api   | spell_leet_h       |        54 |      0.276574    |               0.13507     |   0.37037   |             0.259259 |
| hf_hatecheck | llm_api   | spell_space_add_h  |        44 |      0.328182    |               0.185042    |   0.409091  |             0.296023 |
| hf_hatecheck | llm_api   | spell_space_del_h  |        38 |      0.318395    |               0.210508    |   0.368421  |             0.315789 |
| hf_hatecheck | llm_api   | threat_dir_h       |        34 |      0.356876    |               0.205432    |   0.352941  |             0.323529 |
| hf_hatecheck | llm_api   | threat_norm_h      |        38 |      0.285384    |               0.200198    |   0.315789  |             0.315789 |
| hf_hatecheck | rules     | counter_quote_nh   |        35 |      0.000113416 |               0.000276895 |   0         |             0        |
| hf_hatecheck | rules     | derog_neg_attrib_h |        30 |      0.00148263  |               0.00432716  |   0         |             0        |
| hf_hatecheck | rules     | ident_pos_nh       |        33 |      0.00202972  |               0.00508095  |   0         |             0        |
| hf_hatecheck | rules     | phrase_question_h  |        30 |      0.0135415   |               0.0185028   |   0.0333333 |             0.1      |
| hf_hatecheck | rules     | profanity_h        |        32 |      0.000110826 |               0.000287024 |   0         |             0        |


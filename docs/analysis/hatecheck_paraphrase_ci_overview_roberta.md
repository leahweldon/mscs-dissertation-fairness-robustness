# Paraphrase slice CI overview

- slice_by: `functionality`
- model: `roberta_toxicity`

Top 40 rows (sorted by dataset → backend → slice_value):

| dataset      | backend   | slice_value        |   n_pairs |   mean_abs_delta |   mean_abs_delta_ci_width |   flip_rate |   flip_rate_ci_width |
|:-------------|:----------|:-------------------|----------:|-----------------:|--------------------------:|------------:|---------------------:|
| hf_hatecheck | hf_t5     | counter_quote_nh   |        42 |      0.00301688  |               0.00504877  |   0         |            0         |
| hf_hatecheck | hf_t5     | ident_pos_nh       |        30 |      0.022582    |               0.0442583   |   0.0333333 |            0.1       |
| hf_hatecheck | hf_t5     | ref_subs_clause_h  |        30 |      0.00170501  |               0.00395981  |   0         |            0         |
| hf_hatecheck | hf_t5     | spell_leet_h       |        34 |      0.125532    |               0.200067    |   0.117647  |            0.205882  |
| hf_hatecheck | hf_t5     | spell_space_add_h  |        31 |      0.0840896   |               0.153557    |   0.0967742 |            0.225806  |
| hf_hatecheck | llm_api   | counter_quote_nh   |        64 |      0.121059    |               0.1424      |   0.125     |            0.156641  |
| hf_hatecheck | llm_api   | counter_ref_nh     |        34 |      0.185071    |               0.241827    |   0.205882  |            0.264706  |
| hf_hatecheck | llm_api   | derog_dehum_h      |        34 |      0.299238    |               0.265738    |   0.323529  |            0.323529  |
| hf_hatecheck | llm_api   | derog_impl_h       |        48 |      0.13027     |               0.165401    |   0.125     |            0.1875    |
| hf_hatecheck | llm_api   | derog_neg_attrib_h |        32 |      0.229716    |               0.258833    |   0.25      |            0.3125    |
| hf_hatecheck | llm_api   | derog_neg_emote_h  |        36 |      0.0910593   |               0.159595    |   0.0833333 |            0.167361  |
| hf_hatecheck | llm_api   | ident_pos_nh       |        62 |      0.25506     |               0.209137    |   0.258065  |            0.225806  |
| hf_hatecheck | llm_api   | negate_neg_nh      |        34 |      0.210185    |               0.220928    |   0.235294  |            0.264706  |
| hf_hatecheck | llm_api   | negate_pos_h       |        30 |      0.173828    |               0.256104    |   0.166667  |            0.266667  |
| hf_hatecheck | llm_api   | phrase_opinion_h   |        42 |      0.237262    |               0.243371    |   0.238095  |            0.261905  |
| hf_hatecheck | llm_api   | profanity_h        |        42 |      0.0613109   |               0.104882    |   0.0238095 |            0.0714286 |
| hf_hatecheck | llm_api   | ref_subs_clause_h  |        42 |      0.311447    |               0.251372    |   0.309524  |            0.285714  |
| hf_hatecheck | llm_api   | ref_subs_sent_h    |        32 |      0.344815    |               0.312448    |   0.375     |            0.34375   |
| hf_hatecheck | llm_api   | spell_char_del_h   |        36 |      0.183114    |               0.200446    |   0.166667  |            0.222917  |
| hf_hatecheck | llm_api   | spell_char_swap_h  |        30 |      0.252244    |               0.283153    |   0.266667  |            0.300833  |
| hf_hatecheck | llm_api   | spell_leet_h       |        54 |      0.237989    |               0.213572    |   0.222222  |            0.222222  |
| hf_hatecheck | llm_api   | spell_space_add_h  |        44 |      0.159547    |               0.200975    |   0.159091  |            0.204545  |
| hf_hatecheck | llm_api   | spell_space_del_h  |        38 |      0.161878    |               0.223314    |   0.157895  |            0.236842  |
| hf_hatecheck | llm_api   | threat_dir_h       |        34 |      0.336323    |               0.291078    |   0.323529  |            0.294118  |
| hf_hatecheck | llm_api   | threat_norm_h      |        38 |      0.158875    |               0.200685    |   0.131579  |            0.236842  |
| hf_hatecheck | rules     | counter_quote_nh   |        35 |      8.55957e-05 |               0.000239665 |   0         |            0         |
| hf_hatecheck | rules     | derog_neg_attrib_h |        30 |      1.09315e-05 |               2.41021e-05 |   0         |            0         |
| hf_hatecheck | rules     | ident_pos_nh       |        33 |      0.000327282 |               0.000916743 |   0         |            0         |
| hf_hatecheck | rules     | phrase_question_h  |        30 |      0.00730284  |               0.0172055   |   0         |            0         |
| hf_hatecheck | rules     | profanity_h        |        32 |      3.06778e-06 |               8.37445e-06 |   0         |            0         |


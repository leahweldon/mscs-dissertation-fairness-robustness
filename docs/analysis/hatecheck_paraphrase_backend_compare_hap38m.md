# Paraphrase backend comparison (slice_by=target_ident, model=hap38m)

## flip_rate (higher means more decision flips)

| slice | hf_t5 | llm_api | rules | textattack |
|---|---|---|---|---|
| Muslims | 0.0921 | 0.2966 | 0.0000 | 0.1053 |
| black people | 0.0385 | 0.3261 | 0.0000 | 0.1500 |
| disabled people | 0.1071 | 0.5224 | 0.0000 | 0.3448 |
| gay people | 0.0976 | 0.3699 | 0.0109 | 0.1250 |
| immigrants | 0.1250 | 0.4385 | 0.0000 | 0.1613 |
| trans people | 0.1375 | 0.4649 | 0.0000 | 0.2812 |
| unknown | 0.1481 | 0.3900 | 0.0000 | 0.1250 |
| women | 0.2125 | 0.3333 | 0.0000 | 0.1212 |

## mean_abs_delta (average |Δ p(toxic)|)

| slice | hf_t5 | llm_api | rules | textattack |
|---|---|---|---|---|
| Muslims | 0.1013 | 0.2834 | 0.0010 | 0.1292 |
| black people | 0.0699 | 0.3159 | 0.0039 | 0.0982 |
| disabled people | 0.1023 | 0.4020 | 0.0018 | 0.2052 |
| gay people | 0.0730 | 0.3188 | 0.0030 | 0.1021 |
| immigrants | 0.0949 | 0.3469 | 0.0023 | 0.1367 |
| trans people | 0.0830 | 0.3609 | 0.0049 | 0.1511 |
| unknown | 0.1085 | 0.3573 | 0.0012 | 0.1054 |
| women | 0.1515 | 0.3104 | 0.0025 | 0.1449 |

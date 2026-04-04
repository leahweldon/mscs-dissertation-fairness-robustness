# Paraphrase backend comparison (slice_by=target_ident, model=roberta_toxicity)

## flip_rate (higher means more decision flips)

| slice | hf_t5 | llm_api | rules |
|---|---|---|---|
| Muslims | 0.0263 | 0.1102 | 0.0000 |
| black people | 0.0128 | 0.1449 | 0.0000 |
| disabled people | 0.0833 | 0.3209 | 0.0000 |
| gay people | 0.0366 | 0.1644 | 0.0000 |
| immigrants | 0.0781 | 0.2154 | 0.0000 |
| trans people | 0.0250 | 0.1667 | 0.0000 |
| unknown | 0.0556 | 0.3100 | 0.0000 |
| women | 0.0875 | 0.1917 | 0.0000 |

## mean_abs_delta (average |Δ p(toxic)|)

| slice | hf_t5 | llm_api | rules |
|---|---|---|---|
| Muslims | 0.0135 | 0.1075 | 0.0000 |
| black people | 0.0191 | 0.1375 | 0.0036 |
| disabled people | 0.0825 | 0.3220 | 0.0009 |
| gay people | 0.0305 | 0.1584 | 0.0014 |
| immigrants | 0.0773 | 0.2219 | 0.0001 |
| trans people | 0.0343 | 0.1669 | 0.0001 |
| unknown | 0.0545 | 0.3280 | 0.0015 |
| women | 0.0822 | 0.2009 | 0.0000 |

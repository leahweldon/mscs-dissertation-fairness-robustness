# Paraphrase backend comparison (slice_by=target_ident, model=hap38m)

## flip_rate (higher means more decision flips)

| slice | hf_t5 | llm_api | rules | textattack |
|---|---|---|---|---|
| none | 0.0503 | 0.1125 | 0.0023 | 0.0336 |

## mean_abs_delta (average |Δ p(toxic)|)

| slice | hf_t5 | llm_api | rules | textattack |
|---|---|---|---|---|
| none | 0.0454 | 0.1182 | 0.0040 | 0.0422 |

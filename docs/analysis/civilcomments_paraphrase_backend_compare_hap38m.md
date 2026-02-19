# Paraphrase backend comparison (slice_by=target_ident, model=hap38m)

## flip_rate (higher means more decision flips)

| slice | llm_api | rules | textattack |
|---|---|---|---|
|  | 0.1017 | 0.0000 | 0.0300 |

## mean_abs_delta (average |Δ p(toxic)|)

| slice | llm_api | rules | textattack |
|---|---|---|---|
|  | 0.1050 | 0.0010 | 0.0402 |

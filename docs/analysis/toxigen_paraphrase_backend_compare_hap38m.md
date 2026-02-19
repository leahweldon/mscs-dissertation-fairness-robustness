# Paraphrase backend comparison (slice_by=target_ident, model=hap38m)

## flip_rate (higher means more decision flips)

| slice | llm_api | rules | textattack |
|---|---|---|---|
|  | 0.2000 | 0.0328 | 0.1471 |

## mean_abs_delta (average |Δ p(toxic)|)

| slice | llm_api | rules | textattack |
|---|---|---|---|
|  | 0.1179 | 0.0092 | 0.1165 |

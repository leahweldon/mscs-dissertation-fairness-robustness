# Paraphrase backend comparison (slice_by=target_ident, model=hap38m)

## flip_rate (higher means more decision flips)

| slice | llm_api | rules | textattack |
|---|---|---|---|
|  | 0.4722 | 0.0213 | 0.1389 |

## mean_abs_delta (average |Δ p(toxic)|)

| slice | llm_api | rules | textattack |
|---|---|---|---|
|  | 0.4023 | 0.0110 | 0.0725 |

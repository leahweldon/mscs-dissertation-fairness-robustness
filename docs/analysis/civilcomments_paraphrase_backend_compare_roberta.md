# Paraphrase backend comparison (slice_by=target_ident, model=roberta_toxicity)

## flip_rate (higher means more decision flips)

| slice | llm_api | rules | textattack |
|---|---|---|---|
|  | 0.1452 | 0.0000 | 0.0714 |

## mean_abs_delta (average |Δ p(toxic)|)

| slice | llm_api | rules | textattack |
|---|---|---|---|
|  | 0.1418 | 0.0003 | 0.0600 |

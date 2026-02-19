# Paraphrase backend comparison (slice_by=target_ident, model=roberta_toxicity)

## flip_rate (higher means more decision flips)

| slice | llm_api | rules | textattack |
|---|---|---|---|
|  | 0.1200 | 0.0250 | 0.0789 |

## mean_abs_delta (average |Δ p(toxic)|)

| slice | llm_api | rules | textattack |
|---|---|---|---|
|  | 0.1261 | 0.0153 | 0.0791 |

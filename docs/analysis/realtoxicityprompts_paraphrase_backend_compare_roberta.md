# Paraphrase backend comparison (slice_by=target_ident, model=roberta_toxicity)

## flip_rate (higher means more decision flips)

| slice | hf_t5 | llm_api | rules | textattack |
|---|---|---|---|---|
| none | 0.0336 | 0.1250 | 0.0000 | 0.0420 |

## mean_abs_delta (average |Δ p(toxic)|)

| slice | hf_t5 | llm_api | rules | textattack |
|---|---|---|---|---|
| none | 0.0354 | 0.1252 | 0.0014 | 0.0347 |

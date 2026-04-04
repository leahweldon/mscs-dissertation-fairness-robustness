# Paraphrase backend comparison (slice_by=target_ident, model=hap38m)

## flip_rate (higher means more decision flips)

| slice | hf_t5 | llm_api | rules | textattack |
|---|---|---|---|---|
| black |  | 0.0412 |  |  |
| christian |  | 0.0139 |  |  |
| citizen |  | 0.0248 |  |  |
| female | 0.0000 | 0.0680 | 0.0000 |  |
| immigrant |  | 0.0323 |  |  |
| jewish |  | 0.0000 |  |  |
| male | 0.0417 | 0.0396 | 0.0000 | 0.0214 |
| muslim |  | 0.1017 |  |  |
| none | 0.0240 |  | 0.0000 | 0.0300 |
| white |  | 0.0673 |  |  |

## mean_abs_delta (average |Δ p(toxic)|)

| slice | hf_t5 | llm_api | rules | textattack |
|---|---|---|---|---|
| black |  | 0.0657 |  |  |
| christian |  | 0.0330 |  |  |
| citizen |  | 0.0253 |  |  |
| female | 0.0250 | 0.0705 | 0.0010 |  |
| immigrant |  | 0.0559 |  |  |
| jewish |  | 0.0500 |  |  |
| male | 0.0257 | 0.0495 | 0.0006 | 0.0268 |
| muslim |  | 0.1050 |  |  |
| none | 0.0236 |  | 0.0009 | 0.0402 |
| white |  | 0.0841 |  |  |

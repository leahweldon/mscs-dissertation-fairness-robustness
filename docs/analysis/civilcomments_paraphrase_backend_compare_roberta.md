# Paraphrase backend comparison (slice_by=target_ident, model=roberta_toxicity)

## flip_rate (higher means more decision flips)

| slice | hf_t5 | llm_api | rules | textattack |
|---|---|---|---|---|
| black |  | 0.1443 |  |  |
| christian |  | 0.0694 |  |  |
| citizen |  | 0.0579 |  |  |
| female | 0.0000 | 0.1165 | 0.0000 |  |
| immigrant |  | 0.1452 |  |  |
| jewish |  | 0.1333 |  |  |
| male | 0.0333 | 0.0842 | 0.0000 | 0.0714 |
| muslim |  | 0.1356 |  |  |
| none | 0.0240 |  | 0.0000 | 0.0600 |
| white |  | 0.0865 |  |  |

## mean_abs_delta (average |Δ p(toxic)|)

| slice | hf_t5 | llm_api | rules | textattack |
|---|---|---|---|---|
| black |  | 0.1325 |  |  |
| christian |  | 0.0614 |  |  |
| citizen |  | 0.0496 |  |  |
| female | 0.0050 | 0.1155 | 0.0000 |  |
| immigrant |  | 0.1418 |  |  |
| jewish |  | 0.1486 |  |  |
| male | 0.0304 | 0.0800 | 0.0002 | 0.0600 |
| muslim |  | 0.1425 |  |  |
| none | 0.0234 |  | 0.0003 | 0.0557 |
| white |  | 0.1197 |  |  |

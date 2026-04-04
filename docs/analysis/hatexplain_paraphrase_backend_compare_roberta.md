# Paraphrase backend comparison (slice_by=target_ident, model=roberta_toxicity)

## flip_rate (higher means more decision flips)

| slice | hf_t5 | llm_api | rules | textattack |
|---|---|---|---|---|
| black |  | 0.2381 |  |  |
| female | 0.0417 | 0.3468 | 0.0106 | 0.1000 |
| immigrant |  | 0.1471 |  |  |
| jewish |  | 0.3684 |  |  |
| male | 0.0882 | 0.3000 | 0.0081 | 0.1296 |
| muslim | 0.1176 | 0.2222 | 0.0000 |  |
| none | 0.0336 | 0.3483 | 0.0090 | 0.0550 |
| white | 0.0172 | 0.3511 | 0.0139 | 0.1389 |

## mean_abs_delta (average |Δ p(toxic)|)

| slice | hf_t5 | llm_api | rules | textattack |
|---|---|---|---|---|
| black |  | 0.2425 |  |  |
| female | 0.0361 | 0.3198 | 0.0032 | 0.1125 |
| immigrant |  | 0.1407 |  |  |
| jewish |  | 0.3833 |  |  |
| male | 0.0878 | 0.3182 | 0.0055 | 0.1192 |
| muslim | 0.1262 | 0.2450 | 0.0012 |  |
| none | 0.0431 | 0.3393 | 0.0067 | 0.0632 |
| white | 0.0323 | 0.3567 | 0.0097 | 0.1095 |

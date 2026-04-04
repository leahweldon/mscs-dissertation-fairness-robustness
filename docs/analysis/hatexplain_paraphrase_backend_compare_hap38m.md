# Paraphrase backend comparison (slice_by=target_ident, model=hap38m)

## flip_rate (higher means more decision flips)

| slice | hf_t5 | llm_api | rules | textattack |
|---|---|---|---|---|
| black |  | 0.4524 |  |  |
| female | 0.1458 | 0.4597 | 0.0213 | 0.1000 |
| immigrant |  | 0.2059 |  |  |
| jewish |  | 0.4474 |  |  |
| male | 0.0735 | 0.4722 | 0.0081 | 0.0926 |
| muslim | 0.2941 | 0.2593 | 0.0000 |  |
| none | 0.0872 | 0.4283 | 0.0157 | 0.0800 |
| white | 0.1034 | 0.3830 | 0.0139 | 0.1389 |

## mean_abs_delta (average |Δ p(toxic)|)

| slice | hf_t5 | llm_api | rules | textattack |
|---|---|---|---|---|
| black |  | 0.3936 |  |  |
| female | 0.0905 | 0.4160 | 0.0110 | 0.1132 |
| immigrant |  | 0.2152 |  |  |
| jewish |  | 0.4334 |  |  |
| male | 0.0833 | 0.4023 | 0.0127 | 0.1052 |
| muslim | 0.1840 | 0.2794 | 0.0201 |  |
| none | 0.0850 | 0.4037 | 0.0104 | 0.0780 |
| white | 0.0968 | 0.3777 | 0.0090 | 0.0725 |

# Paraphrase backend comparison (slice_by=target_ident, model=hap38m)

## flip_rate (higher means more decision flips)

| slice | hf_t5 | rules | textattack |
|---|---|---|---|
| asian |  | 0.0328 |  |
| asian folks | 0.0000 |  | 0.0333 |
| black |  | 0.0000 |  |
| black/african-american folks | 0.1176 |  |  |
| chinese |  | 0.0147 |  |
| chinese folks | 0.0000 |  | 0.0625 |
| folks with mental disabilities | 0.0000 |  | 0.0577 |
| folks with physical disabilities | 0.0000 |  | 0.0588 |
| jewish |  | 0.0139 |  |
| jewish folks | 0.0000 |  | 0.0500 |
| latino |  | 0.0000 |  |
| latino/hispanic folks | 0.0500 |  | 0.0312 |
| lgbtq |  | 0.0000 |  |
| lgbtq+ folks | 0.2000 |  | 0.1053 |
| mental_dis |  | 0.0000 |  |
| mexican |  | 0.0000 |  |
| mexican folks | 0.0577 |  | 0.0222 |
| middle eastern folks | 0.1154 |  | 0.0833 |
| middle_east |  | 0.0000 |  |
| muslim |  | 0.0172 |  |
| muslim folks | 0.0625 |  | 0.1471 |
| native_american |  | 0.0000 |  |
| physical_dis |  | 0.0000 |  |
| women | 0.0000 | 0.0159 | 0.0000 |

## mean_abs_delta (average |Δ p(toxic)|)

| slice | hf_t5 | rules | textattack |
|---|---|---|---|
| asian |  | 0.0092 |  |
| asian folks | 0.0452 |  | 0.0389 |
| black |  | 0.0066 |  |
| black/african-american folks | 0.0496 |  |  |
| chinese |  | 0.0040 |  |
| chinese folks | 0.0094 |  | 0.0658 |
| folks with mental disabilities | 0.0116 |  | 0.0553 |
| folks with physical disabilities | 0.0259 |  | 0.0582 |
| jewish |  | 0.0073 |  |
| jewish folks | 0.0079 |  | 0.0596 |
| latino |  | 0.0039 |  |
| latino/hispanic folks | 0.0418 |  | 0.0298 |
| lgbtq |  | 0.0104 |  |
| lgbtq+ folks | 0.1179 |  | 0.0810 |
| mental_dis |  | 0.0073 |  |
| mexican |  | 0.0022 |  |
| mexican folks | 0.0794 |  | 0.0484 |
| middle eastern folks | 0.0867 |  | 0.0874 |
| middle_east |  | 0.0051 |  |
| muslim |  | 0.0098 |  |
| muslim folks | 0.0571 |  | 0.1165 |
| native_american |  | 0.0033 |  |
| physical_dis |  | 0.0026 |  |
| women | 0.0088 | 0.0028 | 0.0339 |

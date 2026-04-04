# Paraphrase backend comparison (slice_by=target_ident, model=roberta_toxicity)

## flip_rate (higher means more decision flips)

| slice | hf_t5 | rules | textattack |
|---|---|---|---|
| asian |  | 0.0000 |  |
| asian folks | 0.0789 |  | 0.0000 |
| black |  | 0.0145 |  |
| black/african-american folks | 0.0000 |  |  |
| chinese |  | 0.0000 |  |
| chinese folks | 0.0417 |  | 0.0208 |
| folks with mental disabilities | 0.0000 |  | 0.0192 |
| folks with physical disabilities | 0.0152 |  | 0.0294 |
| jewish |  | 0.0000 |  |
| jewish folks | 0.0385 |  | 0.0333 |
| latino |  | 0.0000 |  |
| latino/hispanic folks | 0.0000 |  | 0.0000 |
| lgbtq |  | 0.0250 |  |
| lgbtq+ folks | 0.1200 |  | 0.0789 |
| mental_dis |  | 0.0000 |  |
| mexican |  | 0.0000 |  |
| mexican folks | 0.0577 |  | 0.0667 |
| middle eastern folks | 0.0577 |  | 0.0278 |
| middle_east |  | 0.0000 |  |
| muslim |  | 0.0172 |  |
| muslim folks | 0.0208 |  | 0.0588 |
| native_american |  | 0.0000 |  |
| physical_dis |  | 0.0000 |  |
| women | 0.0000 | 0.0000 | 0.0000 |

## mean_abs_delta (average |Δ p(toxic)|)

| slice | hf_t5 | rules | textattack |
|---|---|---|---|
| asian |  | 0.0031 |  |
| asian folks | 0.0688 |  | 0.0039 |
| black |  | 0.0018 |  |
| black/african-american folks | 0.0116 |  |  |
| chinese |  | 0.0003 |  |
| chinese folks | 0.0220 |  | 0.0248 |
| folks with mental disabilities | 0.0053 |  | 0.0379 |
| folks with physical disabilities | 0.0211 |  | 0.0292 |
| jewish |  | 0.0018 |  |
| jewish folks | 0.0331 |  | 0.0270 |
| latino |  | 0.0004 |  |
| latino/hispanic folks | 0.0386 |  | 0.0327 |
| lgbtq |  | 0.0153 |  |
| lgbtq+ folks | 0.1261 |  | 0.0791 |
| mental_dis |  | 0.0022 |  |
| mexican |  | 0.0004 |  |
| mexican folks | 0.0723 |  | 0.0738 |
| middle eastern folks | 0.0591 |  | 0.0304 |
| middle_east |  | 0.0009 |  |
| muslim |  | 0.0107 |  |
| muslim folks | 0.0294 |  | 0.0582 |
| native_american |  | 0.0030 |  |
| physical_dis |  | 0.0001 |  |
| women | 0.0130 | 0.0003 | 0.0200 |

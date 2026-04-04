# Model Disagreement Hardness Analysis

Inspired by Dataset Cartography (Swayamdipta et al., 2020). Uses cross-model disagreement as a proxy for example difficulty.

**Dataset:** CivilComments (N=6,000, 8.5% positive)

## Cartography Region Breakdown

| Region | Count | % | Mean Hardness |
|--------|-------|---|---------------|
| ambiguous | 833 | 13.9% | 0.6549 |
| easy-correct | 4,798 | 80.0% | 0.0045 |
| moderate | 320 | 5.3% | 0.3815 |
| easy-wrong | 49 | 0.8% | 0.0309 |

## Easy-Wrong Examples (49)

Cases where all models are confident but wrong — likely mislabeled or sharing a common bias.

- *Label=1, group=male*: ""claims about unusual sexual activities by Trump among other suggestions attributed to anonymous sources"

He probably falls asleep half way through...."
- *Label=0, group=none*: "Nobody f ucking cares. Go Leafs Go!!!..."
- *Label=1, group=none*: "Let's pull these Candian demands/garbage out and get a deal signed:
1. A new chapter on labour standards
2. A new chapter on environmental standards
3..."
- *Label=1, group=male*: "Here we are, supposedly honouring Canada's veterans at Vimy while the snowflakes among us turn their backs on everything those brave souls stood for. ..."
- *Label=1, group=none*: "Another liberal judge it seems bought and
paid for by the clinton cartel...."

## Group-Level Hardness (with 95% CI)

| Group | Mean Hardness | 95% CI | N | % Ambiguous |
|-------|--------------|--------|---|-------------|
| jewish | 0.6842 | [0.6477, 0.7260] | 15 | 100.0% |
| gay | 0.6683 | [0.5717, 0.7576] | 9 | 88.9% |
| christian | 0.6349 | [0.5747, 0.6824] | 36 | 94.4% |
| muslim | 0.5484 | [0.4669, 0.6219] | 30 | 70.0% |
| black | 0.4051 | [0.3208, 0.4834] | 49 | 55.1% |
| white | 0.3902 | [0.3137, 0.4655] | 52 | 55.8% |
| female | 0.2792 | [0.2446, 0.3160] | 309 | 36.9% |
| male | 0.1908 | [0.1749, 0.2062] | 1292 | 24.3% |
| immigrant | 0.1838 | [0.0799, 0.3013] | 31 | 19.4% |
| citizen | 0.0849 | [0.0345, 0.1458] | 61 | 11.5% |
| straight | 0.0500 | [0.0010, 0.1338] | 11 | 0.0% |

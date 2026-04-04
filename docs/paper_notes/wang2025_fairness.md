# Paper Notes – Fairness through Difference Awareness: Measuring Desired Group Discrimination in LLMs

**Citation:** Wang, A., Phan, M., Ho, D. E., & Koyejo, S. (2025). *ACL 2025 (Long Papers).*  
**Link:** arXiv: https://arxiv.org/abs/2502.01926  |  ACL Anthology: https://aclanthology.org/2025.acl-long.341/  
**Type:** Paper (fairness theory + benchmark + metrics)

## Core Idea
Most fairness benchmarks reward difference unawareness — treating all groups identically. This paper defines **difference awareness**: models should treat groups differently when appropriate (e.g., in legal or harm contexts). Two metrics are introduced: **DiffAware** (recall of warranted differences) and **CtxtAware** (precision — differentiating only when appropriate).

## Key Methods
- An 8-benchmark, 16k-question suite: 4 descriptive (Religion, Occupation, Legal, Asylum) and 4 normative (BBQ harm, SBF harm, Affirmative Action, Cultural Appropriation).  
- Each benchmark includes 1k items where difference is warranted and 1k where equality is warranted.  
- Ten instruction-tuned LLMs evaluated; DiffAware and CtxtAware computed for each.

## Results / Findings
- Models that saturate prior fairness benchmarks (BBQ/DiscrimEval) do not perform well on difference-aware metrics.  
- CtxtAware increases with model capability (MMLU); DiffAware does not — requiring alignment rather than scale.  
- Debiasing prompts ("be unbiased / ignore protected attributes") frequently reduce DiffAware by erasing legitimate differences.  
- Benchmarks show heterogeneous correlation; results should not be collapsed into a single score.

## Dissertation Relevance
- DiffAware and CtxtAware analogues are applicable to classifier evaluation: when group-specific harm is relevant, the classifier should rank the more harmed target higher (DiffAware); when contexts should be treated equally, it should not differentiate (CtxtAware).  
- The paired test-set design — normative harm plus descriptive legality — is directly adaptable for constructing toxicity classifier test cases, and standard debiasing approaches can be checked for whether they suppress warranted differences.

## Useful Resources
- Benchmark code and data: https://github.com/Angelina-Wang/difference_awareness  
- Example prompts and scenario IDs for running models; analysis scripts included.

## Notes
- The paired-item design maps naturally onto toxicity classifiers via group-swapped statements.  
- N1/N2-style harm pairs and D3/D4-style legality/asylum facts are the most directly transferable benchmark structures.  
- Reporting both DiffAware and CtxtAware alongside standard fairness metrics captures the trade-off that single-metric evaluations miss.

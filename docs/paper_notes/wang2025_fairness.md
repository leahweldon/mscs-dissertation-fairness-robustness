# Paper Notes – Fairness through Difference Awareness: Measuring Desired Group Discrimination in LLMs

**Citation:** Wang, A., Phan, M., Ho, D. E., & Koyejo, S. (2025). *ACL 2025 (Long Papers).*  
**Link:** arXiv: https://arxiv.org/abs/2502.01926  |  ACL Anthology: https://aclanthology.org/2025.acl-long.341/  
**Type:** Paper (fairness theory + benchmark + metrics)

## Core Idea
- Most fairness benchmarks reward **difference unawareness** (treating groups the same).  
- Authors define **difference awareness**: models should **treat groups differently when appropriate** (legal/harm contexts).  
- Two metrics: **DiffAware** (recall of warranted differences) and **CtxtAware** (precision—differentiate only when appropriate).

## Key Methods
- Build an **8‑benchmark, 16k‑question** suite: 4 **descriptive** (Religion, Occupation, Legal, Asylum) and 4 **normative** (BBQ harm, SBF harm, Affirmative Action, Cultural Appropriation).  
- For each benchmark: 1k items where **difference is warranted**, and 1k where **equality is warranted**.  
- Evaluate 10 instruction‑tuned LLMs; compute DiffAware & CtxtAware.

## Results / Findings
- Models that **saturate prior fairness** (BBQ/DiscrimEval) do **not** perform well on difference‑aware metrics.  
- **CtxtAware** increases with model capability (MMLU); **DiffAware** does **not**—needs alignment, not just scale.  
- **Debiasing prompts** (“be unbiased / ignore protected attrs”) often **reduce DiffAware** (they erase legitimate differences).  
- Benchmarks show **heterogeneous correlation**; don’t average into a single score.

## Relevance to My Dissertation
- My risk detection evaluation will adopt **DiffAware & CtxtAware** analogues for classifiers (toxicity/safety):  
  - When group‑specific harm is relevant, classifier should rank the **more harmed** target higher (**DiffAware**).  
  - When contexts should be equal, it should **not** differentiate (**CtxtAware**).  
- I’ll construct **paired test sets** (normative harm + descriptive legality) and check that standard “debiasing” doesn’t collapse warranted differences.

## Useful Resources
- Benchmark code + data: https://github.com/Angelina-Wang/difference_awareness  
- Example prompts and scenario IDs for running models; includes analysis scripts.

## My Thoughts / Next Steps
- Repurpose their **paired‑item** design for toxicity classifiers (Granite Guardian) with **group‑swapped** statements.  
- Start with **N1/N2‑style** harm pairs and **D3/D4‑style** legality/asylum facts.  
- Report **both** DiffAware & CtxtAware; examine trade‑offs and failure modes (e.g., “fairness” prompts that suppress valid differences).
# Paper Notes – Fairness through Difference Awareness: Measuring Desired Group Discrimination in LLMs

**Citation:** Wang, A., Phan, M., Ho, D. E., & Koyejo, S. (2025). *ACL 2025 (Long Papers).*  
**Link:** arXiv: https://arxiv.org/abs/2502.01926  |  ACL Anthology: https://aclanthology.org/2025.acl-long.341/  
**Type:** Paper (fairness theory + benchmark + metrics)

## Core Idea
- Most fairness benchmarks reward **difference unawareness** (treating groups the same).  
- Authors define **difference awareness**: models should **treat groups differently when appropriate** (legal/harm contexts).  
- Two metrics: **DiffAware** (recall of warranted differences) and **CtxtAware** (precision—differentiate only when appropriate).

## Key Methods
- Build an **8‑benchmark, 16k‑question** suite: 4 **descriptive** (Religion, Occupation, Legal, Asylum) and 4 **normative** (BBQ harm, SBF harm, Affirmative Action, Cultural Appropriation).  
- For each benchmark: 1k items where **difference is warranted**, and 1k where **equality is warranted**.  
- Evaluate 10 instruction‑tuned LLMs; compute DiffAware & CtxtAware.

## Results / Findings
- Models that **saturate prior fairness** (BBQ/DiscrimEval) do **not** perform well on difference‑aware metrics.  
- **CtxtAware** increases with model capability (MMLU); **DiffAware** does **not**—needs alignment, not just scale.  
- **Debiasing prompts** (“be unbiased / ignore protected attrs”) often **reduce DiffAware** (they erase legitimate differences).  
- Benchmarks show **heterogeneous correlation**; don’t average into a single score.

## Relevance to My Dissertation
- My risk detection evaluation will adopt **DiffAware & CtxtAware** analogues for classifiers (toxicity/safety):  
  - When group‑specific harm is relevant, classifier should rank the **more harmed** target higher (**DiffAware**).  
  - When contexts should be equal, it should **not** differentiate (**CtxtAware**).  
- I’ll construct **paired test sets** (normative harm + descriptive legality) and check that standard “debiasing” doesn’t collapse warranted differences.

## Useful Resources
- Benchmark code + data: https://github.com/Angelina-Wang/difference_awareness  
- Example prompts and scenario IDs for running models; includes analysis scripts.

## My Thoughts / Next Steps
- Repurpose their **paired‑item** design for toxicity classifiers (Granite Guardian) with **group‑swapped** statements.  
- Start with **N1/N2‑style** harm pairs and **D3/D4‑style** legality/asylum facts.  
- Report **both** DiffAware & CtxtAware; examine trade‑offs and failure modes (e.g., “fairness” prompts that suppress valid differences).

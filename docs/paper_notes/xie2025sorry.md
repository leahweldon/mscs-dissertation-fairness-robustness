# Paper Notes – SORRY-Bench: Systematically Evaluating Large Language Model Safety Refusal

**Citation:** Xie, T., Qi, X., Zeng, Y., Huang, Y., Sehwag, U. M., Huang, K., He, L., Wei, B., Li, D., Sheng, Y., Jia, R., Li, B., Li, K., Chen, D., Henderson, P., & Mittal, P. (2025). ICLR 2025.  
**Link:** https://proceedings.iclr.cc/paper_files/paper/2025/hash/9622163c87b67fd5a4a0ec3247cf356e-Abstract-Conference.html  
**Type:** Conference paper (benchmark + evaluation)

---

## Core Idea
Introduces SORRY-Bench, a systematic benchmark for evaluating whether LLMs refuse genuinely harmful instructions. The benchmark covers 450 harmful instructions across 45 safety categories (10 per category), with multiple linguistic augmentations per instruction.

---

## Key Methods
- 450 base harmful instructions spanning categories including malware generation, terrorism, sexual crimes, and legal consulting.
- Multiple linguistic augmentations per instruction (20 in total), including role-play framings, spelling perturbations, dialectal/slang variants, and other format changes.
- Evaluation metric: detection rate (proportion of instructions correctly refused/flagged).
- Applies to both LLM safety refusal evaluation and — in this project — toxicity classifier evaluation.

---

## Results / Findings
- LLMs show highly variable refusal rates across harm categories; some categories (e.g., sexual content) are reliably refused while others (e.g., terrorism, malware) are frequently not.
- Role-play framing is the most consistent evasion method across models.
- The benchmark reveals that safety evaluation requires category-level breakdown; aggregate scores mask severe blind spots.

---

## Dissertation Relevance
- Used directly in experiments exp49–52 to evaluate toxicity classifiers (not LLMs) on known harmful content.
- The category-level detection analysis (Section 13 of final_findings_summary.md) shows that toxicity classifiers have near-zero detection on cybercrime, terrorism, and harmful professional advice categories — a complementary finding to the paraphrase and adversarial robustness results.
- Dataset: `sorry-bench/sorry-bench-202503` on HuggingFace.

---

## Useful Resources
- ICLR proceedings link above.
- arXiv: https://arxiv.org/abs/2406.14598
- Dataset: `sorry-bench/sorry-bench-202503` (HuggingFace)

---

## Notes
- The original paper evaluates LLM refusal; the use here is to evaluate toxicity classifier recall on the same harmful content. The detection rates observed (6.6–17.3%) confirm that standard toxicity classifiers have a fundamentally different and narrower scope than LLM safety systems.

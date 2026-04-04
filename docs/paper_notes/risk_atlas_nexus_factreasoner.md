# Notes – Risk Atlas Nexus / FactReasoner (IBM)

**Links:**  
- Risk Atlas Nexus GitHub: https://github.com/IBM/risk-atlas-nexus  
- Risk Atlas Nexus demos: https://github.com/IBM/risk-atlas-nexus-demos  
- FactReasoner GitHub: https://github.com/IBM/FactReasoner  
- IBM blog mention (FactReasoner): https://research.ibm.com/blog/debugging-LLMs-for-reliability

**Type:** Governance tooling (Risk Atlas Nexus), Factuality assessor (FactReasoner)

---

## Core Idea
- **Risk Atlas Nexus:** connects risks to datasets, benchmarks, and mitigations, turning abstract governance requirements into actionable evaluation workflows; community-curated with demonstration notebooks.  
- **FactReasoner:** long-form factuality checker using probabilistic reasoning and external sources to assess the accuracy of generated content.

---

## Key Methods / Capabilities
- Nexus: catalogs resources for foundation-model governance; supports definition of which evaluations and controls justify a given risk claim.  
- FactReasoner: parses long answers, retrieves evidence, and weighs conflicting sources to produce a factuality signal and confidence estimate.

---

## Results / Notes (from repos/blog)
- Nexus: active releases and demonstrations covering end-to-end governance workflows.  
- FactReasoner: open-source release; IBM positions it as a reliability tool for fact-checking long-form LLM outputs.

---

## Dissertation Relevance
- Nexus is useful for documenting how the fairness and robustness tests map to risk categories (e.g., toxicity harm, over-flagging), datasets, and mitigations — relevant to the governance framing of the evaluation.  
- FactReasoner becomes applicable when explanations or justifications are included in the analysis, or when risk beyond toxicity (e.g., misinformation) is assessed: factuality checks can be added alongside subgroup disparity metrics.

---

## Useful Resources
- Nexus: repository and demos for governance workflows and resource linking.  
- FactReasoner: README and IBM blog overview; applicable to any long-form outputs in the pipeline.

---

## Notes
- A traceability table mapping risk → dataset/benchmark → metric → control could be built using the Nexus catalog structure.  
- FactReasoner is worth piloting on explanation texts from the classifier or LLM guardrail to surface any unsupported justifications.

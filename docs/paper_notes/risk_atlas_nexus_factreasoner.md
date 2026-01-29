# Notes – Risk Atlas Nexus / FactReasoner (IBM)

**Links:**  
- Risk Atlas Nexus GitHub: https://github.com/IBM/risk-atlas-nexus  
- Risk Atlas Nexus demos: https://github.com/IBM/risk-atlas-nexus-demos  
- FactReasoner GitHub: https://github.com/IBM/FactReasoner  
- IBM blog mention (FactReasoner): https://research.ibm.com/blog/debugging-LLMs-for-reliability

**Type:** Governance tooling (Risk Atlas Nexus), Factuality assessor (FactReasoner)

---

## Core Idea
- **Risk Atlas Nexus**: **connects risks → datasets → benchmarks → mitigations**, turning abstract governance needs into **actionable evaluation workflows**; community‑curated with demos.  
- **FactReasoner**: **long‑form factuality** checker using **probabilistic reasoning** and external sources to assess the **accuracy** of generated content.

---

## Key Methods / Capabilities
- Nexus: catalogs resources for **foundation‑model governance**; helps define **which evaluations** and **controls** support a given risk claim.  
- FactReasoner: parses long answers, **retrieves evidence**, and **weighs conflicting sources** to produce a **factuality signal/confidence**.

---

## Results / Notes (from repos/blog)
- Nexus: active releases and demos to show end‑to‑end usage.  
- FactReasoner: open‑source release; IBM positions it as a **reliability** tool for **fact‑checking** long‑form LLM outputs.

---

## Relevance to My Dissertation
- Use **Nexus** to **document** how my fairness/robustness tests map to **risk categories** (e.g., toxicity harm, over‑flagging), **datasets**, and **mitigations**—useful for the dissertation’s **governance narrative**.  
- Use **FactReasoner** when I include **explanations/justifications** or assess **risk beyond toxicity** (e.g., misinformation): add **factuality checks** alongside subgroup disparity metrics.

---

## Useful Resources
- Nexus: repo + demos for governance workflows and resource linking.  
- FactReasoner: README + IBM blog overview; try on any long‑form outputs in the pipeline.

---

## My Thoughts / Next Steps
- Build a **traceability table** with Nexus: risk → dataset/benchmark → metric → control.  
- Pilot **FactReasoner** on explanation texts from my classifier/LLM guardrail to ensure no **hallucinated justifications**.

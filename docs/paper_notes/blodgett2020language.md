# Paper Notes – Language (Technology) is Power: A Critical Survey of "Bias" in NLP

**Citation:** Blodgett, S. L., Barocas, S., Daumé III, H., & Wallach, H. (2020). ACL 2020, pp. 5454–5476.  
**Link:** https://aclanthology.org/2020.acl-main.485/  
**Type:** Conference paper (critical survey)

---

## Core Idea
A critical analysis of 146 NLP papers that study bias. Argues that the field lacks a shared understanding of what bias means, who it harms, and what normative assumptions underlie bias evaluations. Most papers do not clearly articulate the harm they are targeting, making it difficult to assess whether proposed interventions actually help the affected populations.

---

## Key Methods
- Surveys papers from major NLP venues published up to 2020 that mention "bias" in the context of fairness or social harm.
- Codes papers along three dimensions: (1) motivation (who is harmed and why), (2) proposed intervention, (3) evaluation methodology.
- Analysis reveals systematic gaps: most papers motivate bias as a technical problem rather than a social one, and do not consult or evaluate with affected communities.

---

## Results / Findings
- The majority of surveyed papers do not define the social harm they address with precision.
- Bias evaluations are rarely grounded in documented real-world harms; they test for statistical disparities without connecting them to outcomes.
- Interventions that reduce a measured disparity may not improve outcomes for the populations nominally protected.

---

## Dissertation Relevance
- Provides the normative framing for the dissertation's approach to bias evaluation. The project reports group-level FPR/FNR disparities and connects them to specific deployment harms (over-flagging of minority community content, under-detection of harmful content targeting vulnerable groups), rather than treating disparity as an end in itself.
- The critique of decontextualised bias metrics motivates the group-slice analysis and the human annotation study as ways to ground the quantitative results.

---

## Useful Resources
- ACL Anthology: https://aclanthology.org/2020.acl-main.485/

---

## Notes
- One of the most highly cited papers in the NLP fairness literature (1000+ citations). Reading this paper first is strongly recommended before engaging with the empirical bias literature, as it provides the critical vocabulary for evaluating what "bias reduction" claims actually mean.

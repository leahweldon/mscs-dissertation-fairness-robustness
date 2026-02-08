# Meeting Notes – 2026-02-03 (Individual check-in)

## Metadata
- Date: 2026-02-03
- Type: Individual supervision meeting
- Format: Teams
- Participants: Leah Weldon, Eoin Delaney

## Key admin points
- Deadline discussed as **10 April** (to confirm via programme admin if needed).
- Supervisor believes there are **no downtown presentations** required (to confirm).
- Agreed to move to **weekly or bi-weekly meetings** approaching the deadline.

## Progress update (what I reported)
- Built a solid, config-driven evaluation pipeline from the earlier toy dataset:
  - Runs IBM Granite Guardian HAP-38M and an open RoBERTa toxicity model on the same dataset.
  - Saves predictions and probability scores.
  - Computes standard metrics (precision/recall/F1/AUC) and fairness-relevant metrics (FPR/FNR).
  - Supports threshold sweeps (strict → lenient) and initial calibration inspection.
  - Includes group-based metrics and group-swap/counterfactual tests.
- GitHub documentation system now consolidated:
  - Meeting notes, decision log, action tracker.
  - Reading notes and paper summaries organised.
- Writing has started:
  - Literature review and methodology skeleton drafted.
  - Evaluation section structure started.

## Supervisor guidance and feedback

### Core priority: move to benchmark datasets
- Next step is transitioning from the extended toy dataset to **benchmark datasets**.
- Curated toy data can be a valid contribution, but benchmark datasets strengthen credibility for the second reader.

### Report strategy (how to maximise marks)
- Focus on a report that is logically structured and easy to skim.
- Strong emphasis on **tables and plots** and making the report visually clear.
- Include mathematical definitions where helpful, but avoid making the write-up confusing for the second reader.
- Anticipate reviewer criticism and justify choices explicitly:
  - Why these models?
  - Why these datasets?
  - Why these metrics?
  - Why only 2–3 models?

### Add a third model (optional but recommended)
- Consider including a third comparison model so it is not only “A vs B”.
- A suggested approach is to use a general LLM via prompting (even if not designed for classification) as a “judge” or comparator.
- Mentioned Grok as a possible candidate if feasible.
- Keep scope controlled: small additions done well are better than big pivots.

### Group identification challenge
- Noted that text often does not explicitly state group membership, so we should be clear about how group labels are obtained:
  - Prefer datasets with group labels.
  - If inferring group mention, document rules and limitations.

### Robustness extensions
- Paraphrasing / rewording tests suggested (robustness to semantic-preserving edits).
- Continue small perturbation tests (misspellings, character substitutions).
- Explore counterfactual fairness framing explicitly (“counterfactual fairness” terminology was mentioned).

### Optional stretch idea (image/CLIP)
- Brainstormed a possible image-based extension:
  - Image-caption alignment (CLIP scores).
  - Potential bias via demographic variations and toxic prompts.
- This is optional and only worth pursuing if it clearly strengthens the main story and does not dilute the project.

### Writing timeline and feedback
- Supervisor can review a draft if sent **~2 weeks before deadline** (mid to late March).
- Recommendation: keep “chipping away” at writing while experiments solidify.

### Practical implementation approach
- It is fine to reuse and adapt existing Hugging Face implementations and code examples.
- Rigour matters more than novelty: do solid experiments with clear motivation and analysis.

## Concrete next steps agreed
- Pick and load a benchmark dataset (preferably with group labels).
- Run the current pipeline on benchmark data.
- Consider adding a third model comparator (prompted LLM judge or other baseline).
- Implement paraphrase-based robustness tests.
- Share the repo with Eoin for implementation review and walk-through next meeting.
- Keep building the report structure; focus on visual clarity and defensible choices.

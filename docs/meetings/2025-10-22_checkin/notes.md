# Meeting Notes – 2025-10-22 (Individual check-in)

## Metadata
- Date: 2025-10-22
- Type: Individual supervision meeting
- Format: In person
- Location: Lloyd Building, Office 0.32
- Participants: Leah Weldon, Eoin Delaney

## Main themes of the meeting
This meeting focused on confirming direction, grounding the project in the literature, and planning practical next steps without letting compute or scope become blockers.

## Key guidance and discussion points

### Project direction
- It is reasonable and encouraged to focus the dissertation primarily on **toxicity / risk detection evaluation**.
- The goal should be to **evaluate existing models well**, not to build new models from scratch.
- Applying existing methods and benchmarks to a well-designed evaluation is sufficient for a strong dissertation.

### Fairness framing
- Emphasis on clearly **defining fairness**, not treating it as a vague concept.
- Strong recommendation to anchor fairness discussion in **Angelina (Wang) 2025** and related work on difference awareness.
- Fairness should be assessed via:
  - Subgroup error rates (FPR/FNR)
  - Paired or group-swap tests
  - Context-aware evaluation, not just aggregate metrics

### Start small, then build
- Strong advice to **start with simple English examples** and a small dataset to validate the pipeline.
- Once the pipeline works end-to-end, scaling up is straightforward.
- Pivot if something is not working rather than forcing it.

### Compute and practicality
- Do not let compute be a blocker.
- If needed, experiments can be run on smaller machines initially.
- Running scripts on servers or clusters is a useful skill but not required immediately.
- Using SLS machines first and keeping Callan as a backup is sensible.

### Reading and organisation
- Keep a **reading tracker** and reading folder.
- Use Markdown files for notes on each paper.
- Use Overleaf with BibTeX for references.
- Read older theses/papers to understand structure and expectations.
- NotebookLM suggested as a way to digest large papers and identify relevant sections quickly.

### Models and datasets
- Start with **IBM Granite Guardian HAP** as a baseline.
- Consider adding a simple secondary baseline for comparison.
- Look at Hugging Face models under ~1B parameters.
- Identify suitable benchmarks and datasets for evaluation.

## Actions agreed
- Begin implementing and testing a simple evaluation pipeline on small examples.
- Follow up on compute access (Research IT, SLS machines).
- Continue reading and narrowing down a core paper list.
- Start documenting everything in GitHub for reproducibility.


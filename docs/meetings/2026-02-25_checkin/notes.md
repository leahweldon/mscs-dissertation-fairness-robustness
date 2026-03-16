# Meeting Notes – 2026-02-25 (Individual check-in)

## Metadata
- Date: 2026-02-25
- Type: Individual supervision meeting
- Format: Teams
- Participants: Leah Weldon, Eoin Delaney

## Key admin points
- Presentation scheduled for **March 19–20** (TBC).
- Target: **~10 minutes + questions**.
- Not graded, but important for second reader impression.
- Second reader: **Sylvia (Statistics)** → expect focus on quantification and rigor.

## Progress update (reported)
- Fully config-driven experiment pipeline implemented.
- Multiple benchmark datasets integrated.
- Multi-model evaluation framework working.
- Robustness pipeline implemented (paraphrase-based).
- Human paraphrase validation completed for several datasets.
- Summary-level merge (human quality vs robustness) working.
- Current issue: **low match rate in instance-level linking**.

## Supervisor guidance

### Presentation approach
- Focus on **depth over breadth**.
- Start from the **problem (why hate detection matters)**.
- Explain models at a **high level (input → score)**.
- Use **examples + visualisations**, not just descriptions.
- Only include **1–2 datasets** in detail.

### Technical emphasis
- Be able to clearly explain:
  - robustness (what it means and how it’s measured)
  - calibration (especially if included)
- Expect questions on:
  - how models work
  - how performance is evaluated
  - how success/failure is defined

### Framing
- Prepare:
  - **1–2 clear research questions**
  - **3-sentence project explanation**
- Avoid presenting as “lots of work” without a clear objective.

### Demo guidance
- Demo is optional and can be simple.
- Static examples/plots are sufficient.
- Do not spend excessive time building a UI/demo.

## Key takeaways
- The project is now broad; the challenge is **selection and communication**.
- Presentation should emphasise:
  - clarity
  - understanding
  - strong examples
- Calibration and robustness are strong angles, but must be explained simply.
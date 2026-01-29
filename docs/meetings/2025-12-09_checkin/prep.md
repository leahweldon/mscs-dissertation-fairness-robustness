# Meeting Prep – 2025-12-09 (Individual check-in)

## Purpose
Plan the Dec–Jan dissertation block and agree on concrete next steps for datasets, evaluation focus, and writing.

## High-level plan to confirm
- Build a scalable evaluation framework for toxicity detection (HAP-38M + RoBERTa baseline).
- Move beyond toy examples to 1–2 benchmark datasets with group labels or reliable group proxies.
- Focus on fairness (group disparities) and robustness (thresholding, calibration, paraphrasing, small perturbations).
- Start writing early: intro + literature review + methodology, with clear justification for every design choice.

## Questions to ask
- Which 1–2 datasets should I prioritise (avoid training overlap where possible)?
- How many core papers should I aim to deeply summarise?
- How much focus should go on calibration/threshold trade-offs and harms of false positives?
- Does it make sense to include a small jailbreak/prompt-injection benchmark (e.g., SORRY-Bench) as robustness extension?

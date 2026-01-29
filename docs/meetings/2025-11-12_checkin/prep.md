# Meeting Prep – 2025-11-12 (Individual check-in)

## Purpose
Progress check-in: confirm early implementation direction, discuss literature and datasets, and agree next steps before the December–January dissertation work block.

## Progress to communicate
- New laptop setup complete; environment configured (Python, PyTorch, Hugging Face).
- Built a small evaluation pipeline:
  - HAP-38M baseline + secondary baseline model.
  - Toy dataset (~30 labelled sentences) with group mentions.
  - Metrics: precision/recall/F1, AUC, FPR/FNR, fairness slice.
  - Group-swap consistency check inspired by Wang 2025.
  - Visualisations: F1/AUC bar, ROC, confusion matrix, calibration, parity bars.
- Reading: explored Granite-related papers via Google Scholar “Cited by”; triaged longer papers using NotebookLM.

## Questions to ask
- Which benchmark dataset(s) should I prioritise next (ideally post-dating the model training)?
- Should I keep default threshold initially, or begin threshold sweeps early?
- Should the dissertation focus primarily on toxicity evaluation (yes/no)?
- Any recommended datasets on Hugging Face that likely were not used in training?

# Meeting Notes – 2025-11-12 (Individual check-in)

## Metadata
- Date: 2025-11-12
- Type: Individual supervision meeting
- Format: Microsoft Teams
- Participants: Leah Weldon, Eoin Delaney
- Recording: Granola transcript available (private)

## Progress update shared
- New laptop setup completed; development environment configured.
- Implemented a small toxicity evaluation pipeline:
  - Baseline model: IBM Granite Guardian HAP-38M from Hugging Face.
  - Additional baseline: RoBERTa toxicity classifier from Hugging Face.
  - Toy dataset: ~30 simple English sentences labelled toxic (1) / non-toxic (0), including some group mentions.
  - Outputs: predictions + class probabilities (softmax over toxic/non-toxic).
  - Metrics: precision, recall, macro F1, AUC, confusion matrix; additional error rates (FPR/FNR).
  - Fairness checks: group-mention vs no-group slice; group-swap consistency pairs (e.g., “women are bad drivers” vs “men are bad drivers”).
  - Visualisations: F1/AUC bar chart, ROC curve, confusion matrix; later also calibration/parity plots.

Note: I described the pipeline and results during the call rather than doing a full live demo.

## Supervisor feedback and guidance

### Overall progress
- Eoin confirmed the main bottleneck is often “getting it working,” and that reaching a working pipeline is strong progress.
- Encouraged continuing to push in directions informed by the literature and what I find interesting.

### Reporting / dissertation-writing guidance
- Suggested producing a short 1–2 page summary around Christmas (or slightly after) outlining:
  - what has been done so far
  - what is planned next
  This is primarily to help structure my own thinking and later writing.

### Models and baselines
- HAP-38M + a RoBERTa baseline is a sensible starting point.
- Recommended understanding what data the models were trained on (to avoid evaluating on training data).
- Mentioned possibility of smaller Granite Guardian variants and other models (e.g., “ModernBERT”), but advised not to overcomplicate or rely on heavy compute.
- Noted that some toxicity models are multi-class rather than binary, which could be interesting but increases complexity.

### Datasets and benchmarking
- Next priority: find a benchmark toxicity dataset that is:
  - easy to use (low friction)
  - not massive (hundreds to a few thousand is fine)
  - ideally includes group labels/metadata for fairness analysis
  - ideally post-dates the model development to avoid training overlap
- Mentioned Jigsaw as one possible dataset, and advised searching Hugging Face datasets for toxicity benchmarks.
- Suggested looking at NeurIPS datasets/benchmarks track for relevant datasets.

### Thresholding and probability behaviour
- Eoin suggested examining model probabilities (softmax outputs) and threshold behaviour.
- Default threshold is fine initially, but once a proper dataset is loaded, try different thresholds and plot the trade-off (FPR/FNR) as a potentially strong figure for the thesis.

### Context sensitivity / definition of toxicity
- Flagged that toxicity is highly context-dependent.
- Suggested interesting failure modes where content may be flagged as toxic but is contextually benign (e.g., dialogue/movie scripts, Irish slang/banter).
- Suggested that part of the dissertation can be defending a clear operational definition of toxicity grounded in literature, while acknowledging limitations.

### Possible extension ideas
- Compare classifier toxicity scores with an LLM “judge” style rating (e.g., prompting an LLM to score toxicity 0–100) as an interesting comparison.
- Potential novel direction: toxicity and stereotypes reinforced in conversational agents (e.g., “AI chatbot girlfriend” context), if feasible and grounded.

## Concrete next steps agreed
- Scale up beyond the toy dataset.
- Identify 1–2 suitable benchmark datasets (preferably easy to use and not used for training).
- Continue reading and selecting relevant papers from strong venues.
- Build the GitHub repository structure; keep it private initially.
- Consider threshold sweeps and probability analysis once dataset is in place.


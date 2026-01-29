# Meeting Notes – 2025-12-09 (Individual check-in)

## Metadata
- Date: 2025-12-09
- Type: Individual supervision meeting
- Format: Teams (invite only; no email thread beyond invite)
- Participants: Leah Weldon, Eoin Delaney
- Notes captured: personal notes + key links/messages sent by Eoin during meeting

## Core focus of the meeting
This meeting focused on planning the Dec–Jan dissertation work block and converging on a well-defended evaluation scope that maximises dissertation quality while staying feasible.

## Key guidance and takeaways

### Scope and narrative
- Converge the dissertation around **toxicity detection evaluation** with fairness and robustness as the primary lenses.
- Clearly define “toxicity” and defend the definition using the literature.
- Avoid leaving obvious gaps that invite criticism; defend choices explicitly in the write-up (models, datasets, metrics, thresholds).

### What to write over Christmas / early January
- Produce a short summary of what I am doing over the Dec–Jan block.
- Begin writing early sections: introduction + literature review + methodology.
- Include clear descriptions for every component used (what the model is, what RoBERTa is, what the dataset is, what the metrics mean).

### Dataset strategy
- Prioritise datasets with **group labels** (or good proxies) for group fairness analysis.
- Suggested directions: Jigsaw and Twitter-related toxicity datasets (as candidate sources).
- Check the OxonFair/fairware paper for dataset pointers.

### Fairness and harms framing
- Emphasise harms of false positives in moderation/flagging (over-flagging benign content), and the trade-off between different error types.
- Include counterfactual swapping and context sensitivity as a fairness probe (small context changes can shift probability scores).

### Robustness focus
- Compare model behaviour with and without paraphrasing and small perturbations.
- Note: paraphrasing toxic content via LLMs may sometimes be refused; plan for both manual and automated paraphrase approaches.

### Calibration and thresholding
- Explore calibration and threshold sweeps as a key part of the robustness story.
- This is a strong, reportable analysis (plots + trade-off discussion).

### Literature expectations
- Aim for a set of core papers (suggested range: ~10–15) that are deeply understood and summarised well.
- Use prior papers’ literature reviews as scaffolding for building a strong literature section.

### Practical planning / quality bar
- Choose and read 2 past dissertations to calibrate scope and expected standard.
- Include strong figures in the report with good captions.
- Keep contingency plans in mind if a dataset or approach does not work.

## Specific resources suggested by Eoin (during meeting)
- SORRY-Bench (jailbreak / safety benchmark): https://sorry-bench.github.io
- OxonFair/fairware paper with dataset pointers: https://fairware.cs.umass.edu/papers/Verma.pdf
- Suggested dataset directions: Jigsaw and Twitter
- Suggested analysis themes: calibration and thresholding, and harms from false positives.

## Concrete next steps agreed
- Decide on 1–2 benchmark datasets (group labels preferred).
- Implement threshold sweep plots and calibration analysis on a benchmark dataset.
- Expand evaluation beyond toy set to a “mini experiment” scale (hundreds to thousands).
- Draft core writing sections early (intro, lit review, methodology) and keep progress summarised.
- Build a core reading list (10–15 strong papers) and summarise them well.


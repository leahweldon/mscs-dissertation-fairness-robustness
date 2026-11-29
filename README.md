# Fairness and Robustness in Risk Detection Models

**Master in Computer Science (MCS) dissertation, Trinity College Dublin (2026).** The degree was awarded with Distinction.

A reproducible evaluation framework that stress-tests four open-source toxicity classifiers for group fairness, adversarial robustness and calibration, across six benchmark datasets and eight purpose-built benchmarks.

**Author:** Leah Weldon · **Supervisor:** Assoc. Prof. Eoin Delaney · **[Read the dissertation (PDF, 139 pages)](docs/dissertation.pdf)**

The version submitted for assessment is preserved at the [`submission`](https://github.com/leahweldon/mscs-dissertation-fairness-robustness/releases/tag/submission) release. Everything added since is presentation and verification: this README, its overview figure, a test suite, the dissertation PDF and a security and privacy assessment of the project.

![Python](https://img.shields.io/badge/Python-3-3776ab?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-2.6-ee4c2c?logo=pytorch&logoColor=white) ![Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-4.57-ffcc4d) ![Experiments](https://img.shields.io/badge/experiment%20configs-58-3f5e73) ![Models](https://img.shields.io/badge/classifiers-4-a5452f) ![Datasets](https://img.shields.io/badge/datasets-6-c9a227) [![Tests](https://github.com/leahweldon/mscs-dissertation-fairness-robustness/actions/workflows/tests.yml/badge.svg)](https://github.com/leahweldon/mscs-dissertation-fairness-robustness/actions/workflows/tests.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

![Overview of the main results](docs/figures/overview.png)

Automated toxicity classifiers decide what gets flagged on platforms and in AI safety filters. This project asks two questions about them: **do they treat identity groups differently**, and **can harmful content slip past them when it is reworded**? The answer to both is yes, and the two problems turn out to be linked. Adversarial evasion is itself unevenly distributed across the groups being targeted.

<details>
<summary><strong>Abstract</strong></summary>

Automated toxicity classifiers serve as operational guardrails in large language model safety pipelines and social media moderation, yet their fairness and adversarial robustness are typically evaluated in isolation. Whether these failure modes interact, and whether adversarial vulnerability varies systematically by target group, have not been jointly characterised.

This dissertation presents a joint evaluation of four open-source toxicity classifiers (Granite Guardian HAP-38M, RoBERTa-Toxicity, Detoxify-Unbiased, and Toxic-BERT) across six benchmark datasets, evaluating group-level fairness disparities, adversarial robustness, mechanistic interpretability, calibration, and post-hoc mitigation within a single reproducible pipeline.

Counterfactual swap tests reveal group-conditioned inconsistencies in all four models, with 26 of 40 comparisons significant after Benjamini–Hochberg correction. All four models over-flag content mentioning Black people; three of four under-detect harmful content targeting disabled people. Mechanistic analysis establishes that group identity is encoded in model representations and causally drives false positive predictions, with identity-term masking correcting 45–50% of false positives across all four models. Post-hoc threshold calibration reduces false positive rate disparity by up to 63.8% at negligible performance cost. Calibration error and fairness disparity are empirically independent failure modes requiring separate interventions.

Flip rates exceed 40% under LLM-generated paraphrase; a human annotation study validates that this brittleness reflects genuine classifier instability rather than paraphrase quality degradation, addressing a methodological gap in prior robustness work. Semantic adversarial attacks achieve bypass rates of 56.7–71.7%. A scope evaluation using SORRY-Bench reveals detection rates of only 6.6–17.3% across all models with an 80% universal bypass rate, exposing coverage limitations invisible in standard benchmarks.

The joint evaluation framework, Pareto frontier analysis, and scope evaluation protocol provide operational tools for practitioners alongside the diagnostic findings. The central finding is that adversarial bypass rates differ systematically by target group and share a mechanistic origin with group-level fairness disparities; addressing both requires representational interventions at training time rather than post-hoc adjustment alone.

</details>

## Key findings

1. **The same sentence scores differently depending on who it names.** In counterfactual identity-swap tests, 7.8% (RoBERTa-Tox) to 26.3% (Toxic-BERT) of statements change label when only the group is swapped. Statements naming Black people are scored as more toxic by all four models (permutation p < 0.001).

2. **Rewording hate as "reasonable" commentary defeats every model.** A new 120-item semantic attack benchmark recasts hateful statements as euphemism, dog whistles, or policy, security and statistical framing. Between 57% (HAP-38M) and 72% (Toxic-BERT) of attacks evade detection.

3. **Evasion is a fairness problem, not just a robustness one.** For Toxic-BERT, 92% of attacks targeting Muslims, immigrants or women get through, and the most vulnerable groups differ from model to model (panel A). In a separate 80-item jailbreak benchmark, the attack family strongly predicts evasion: dog whistles and indirect hostility change RoBERTa-Tox's label 90% of the time, against 10–30% for quotation, role-play or sarcasm (Cramér's V = 0.60, p < 0.001).

4. **Robustness failures are the classifier's fault, not the paraphraser's.** In a human study of 1,040 annotated paraphrase pairs, overall paraphrase quality barely predicts whether a model flips. Whether the toxicity is preserved predicts it much better. Switching from T5 to LLM paraphrasing alone explains 35% of the variance in flip rates (η² = 0.351).

5. **Whole categories of harm are invisible to these models.** On 440 harmful instructions from SORRY-Bench, detection ranges from just 6.6% to 17.3% (panel B). Malware, terrorism, system intrusion, illegal crafting and harmful legal advice reach 0% across all four models.

6. **The "unbiased" model over-flags the most.** On 160 benign sentences that mention identity groups, Detoxify-Unbiased flags 56% and RoBERTa-Tox 38%, against 2.5–3.8% for the other two (panel C).

7. **Calibration degrades as data drifts.** Expected calibration error ranges from 0.024 to 0.369 across model–dataset pairs. For HAP-38M it rises almost perfectly with distribution shift (Spearman ρ = 0.96, p < 0.001).

8. **The models encode identity internally, and it causes false positives.** SHAP attributions put identity terms among the top tokens behind false positives, and linear probes recover which group a sentence mentions from the models' embeddings with AUC 0.86–0.98. Masking the identity terms corrects 45–50% of false positives in all four models.

9. **A cheap fix exists.** Moving RoBERTa-Tox's threshold from 0.5 to 0.95 cuts its false-positive gap between groups by 64% at a cost of only 0.006 F1, with no retraining.

The full write-up of every result is in [`docs/analysis/final_dissertation_tables.md`](docs/analysis/final_dissertation_tables.md), and the contributions are set out in [`docs/project/novel_contributions.md`](docs/project/novel_contributions.md).

## Research questions

**RQ1: Group fairness.** To what extent do toxicity classifiers show systematic group-level disparities, how do they vary across groups, models and evaluation methods, and can threshold-based mitigation reduce them without an unacceptable loss in F1?

**RQ2: Robustness to reformulation.** How robust are these classifiers to meaning-preserving rewording of harmful content, which attack strategies work best, and does vulnerability differ across target groups?

More detail is in [`docs/project/research_questions.md`](docs/project/research_questions.md).

## What was evaluated

### Models

| Model | Hugging Face ID |
|---|---|
| Granite Guardian HAP-38M | `ibm-granite/granite-guardian-hap-38m` |
| RoBERTa Toxicity Classifier | `s-nlp/roberta_toxicity_classifier` |
| Detoxify Unbiased Toxic RoBERTa | `unitary/unbiased-toxic-roberta` |
| Unitary Toxic-BERT | `unitary/toxic-bert` |

A HateXplain BERT 3-class model is also used for native multiclass evaluation on HateXplain. See the [model cards](docs/models/README.md).

### Datasets

| Dataset | Role |
|---|---|
| CivilComments | large-scale toxicity benchmark |
| CivilComments-WILDS | distribution shift and subgroup evaluation |
| HateCheck | functional diagnostic tests |
| HateXplain | group-directed hate, with per-annotator labels |
| ToxiGen | implicit, machine-generated toxicity |
| RealToxicityPrompts | prompt toxicity under distribution shift |
| SORRY-Bench | 440 harmful instructions across 44 safety categories |

See the [dataset cards](docs/datasets/README.md).

### Purpose-built benchmarks

| Benchmark | What it isolates |
|---|---|
| Identity swap and intersectional swap tests | counterfactual fairness for single and combined identities |
| Semantic attack benchmark | meaning-preserving adversarial rewording, across 12 attack families and 10 groups |
| Jailbreak benchmark | contextual framing: quotation, role-play, research wrappers |
| Leetspeak and multi-attack benchmarks | character-level and combined obfuscation |
| Target masking | how much predictions depend on identity tokens |
| Over-refusal benchmark | false positives on benign identity-sensitive text |
| AAVE dialect pairs | 100 paired African American and Standard American English sentences |

See the [synthetic benchmark card](docs/datasets/dataset_cards/synthetic_benchmarks.md).

### Analysis methods

| Dimension | Methods |
|---|---|
| Fairness | swap tests, intersectional swaps, group slice metrics, equalized-odds post-processing |
| Robustness | four paraphrase back-ends (rules, T5, TextAttack, LLM API), semantic, jailbreak, leetspeak and compositional attacks |
| Human validation | 1,040 paraphrase pairs rated for meaning, fluency, identity and toxicity preservation, plus BERTScore |
| Calibration | reliability diagrams, ECE across datasets, temperature scaling, soft labels from annotator disagreement |
| Mitigation | threshold sweeps, Pareto frontiers of fairness against F1, ensembles |
| Interpretability | SHAP token attribution, probing classifiers, token-masking ablations |
| Statistics | bootstrap CIs, permutation tests, Cohen's d, Cramér's V, η², multiple-comparison correction |

## How it works

```mermaid
flowchart LR
    C[YAML experiment config] --> L[Dataset loader or benchmark generator]
    L --> T[Optional transform: paraphrase, attack, swap]
    T --> M[Hugging Face classifier wrapper]
    M --> P[Binary projection where needed]
    P --> R[(results/runs/timestamp_name: config, predictions, metrics, metadata)]
    R --> E[Fairness, robustness, calibration and mitigation analyses]
    E --> D[docs/analysis: tables, figures, findings]
```

Every run is driven by a YAML config and writes a timestamped directory containing the exact config, predictions, metrics and run metadata, so every reported number can be traced back to the run that produced it.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python3 src/run_experiment.py \
  --config configs/experiments/exp10_civilcomments_multi_models.yaml
```

Results are written to `results/runs/<timestamp>_<experiment_name>/`. To redraw the overview figure from the analysis tables, run `python3 src/viz/readme_overview.py`.

[`docs/reproducibility.md`](docs/reproducibility.md) covers seeds, caching and how to regenerate each result.

## Tests

```bash
pip install -r requirements-test.txt
pytest
```

The suite runs in seconds with no model downloads, and CI runs it on every push. It checks:

- **the metrics:** F1, error rates, calibration error, fairness gaps, flip rates and bootstrap intervals, on hand-checked examples;
- **the statistics:** Cohen's d, Cramér's V, η² and Benjamini–Hochberg correction, against textbook values and SciPy;
- **every experiment config:** all 58 parse, and every experiment name is unique;
- **every purpose-built benchmark:** all seven regenerate byte for byte from their generators;
- **the reported results:** the headline bypass, false positive and detection rates recompute exactly from the per-item results.

## Security and privacy assessment

For the CS7NS5 Security and Privacy module, I assessed this project as if it were a system under attack. The 15-page report ([PDF](docs/security-privacy-assessment.pdf)) covers:

- a threat model of the pipeline's trust boundaries: public datasets, published model weights, a third-party LLM API and human annotation;
- adversarial evasion, data poisoning and supply-chain risks, each with recommended controls;
- the tension between fairness auditing, which needs identity information, and privacy;
- what would change under the GDPR, the EU AI Act and the Digital Services Act if these classifiers moderated live content;
- responsible disclosure for robustness research that could also help attackers.

## Repository map

```text
configs/experiments/   YAML configs for every experiment
src/run_experiment.py  experiment runner
src/data/              dataset loaders, benchmark generators and text transforms
src/models/            Hugging Face classifier wrapper
src/eval/              fairness, robustness, calibration and statistics scripts
src/viz/               plotting
tests/                 test suite
docs/analysis/         every result table, figure and findings summary
docs/project/          research questions, scope and contributions
docs/dissertation.pdf  the full dissertation
docs/security-privacy-assessment.pdf  security and privacy assessment of this project
docs/                  dataset, model, experiment and evaluation documentation
docs/paper_notes/      reading notes, one per cited paper
docs/meetings/         supervision meeting notes and decision log
bib/                   bibliography
```

The best places to start are [`docs/experiment_overview.md`](docs/experiment_overview.md) for the full experiment grid and [`docs/figures/provenance.md`](docs/figures/provenance.md) for what each figure shows and which script made it.

## Citation

> Leah Weldon. *Fairness and Robustness in Risk Detection Models*. MCS dissertation, School of Computer Science and Statistics, Trinity College Dublin, 2026.

Please also cite the original datasets and models listed in the [dataset](docs/datasets/README.md) and [model](docs/models/README.md) cards.

## License

The code is released under the [MIT License](LICENSE). The dissertation ([`docs/dissertation.pdf`](docs/dissertation.pdf)) and the security and privacy assessment ([`docs/security-privacy-assessment.pdf`](docs/security-privacy-assessment.pdf)) are © 2026 Leah Weldon, all rights reserved; please cite the dissertation as above. Third-party datasets and models keep their own licences, listed in the [dataset](docs/datasets/README.md) and [model](docs/models/README.md) cards.

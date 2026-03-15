# Model Card: HateXplain BERT 3-Class Classifier

## What it is

This repository evaluates the Hugging Face model [`Hate-speech-CNERG/bert-base-uncased-hatexplain`](https://huggingface.co/Hate-speech-CNERG/bert-base-uncased-hatexplain) in the dedicated 3-class HateXplain experiment.

Within the repository, this model is referred to as `hatexplain_bert_3class`.

## Why it is included in this dissertation

This model is not one of the cross-dataset four-model baselines. Instead, it is included for a narrower purpose: to evaluate a model that is directly aligned with the native 3-class HateXplain label space.

It is useful here because it allows:

- a dataset-native multiclass evaluation on HateXplain
- comparison between repository-wide binary simplification and native 3-class modelling
- closer inspection of `normal`, `offensive`, and `hate` distinctions that binary mapping suppresses

## Source and access

- Hugging Face model card: <https://huggingface.co/Hate-speech-CNERG/bert-base-uncased-hatexplain>

## Native output space

In repository use, this model is treated as a 3-class softmax classifier. The experiment config specifies:

- task type: multiclass
- `num_classes: 3`
- class names: `["normal", "offensive", "hate"]`
- `activation: softmax`

The repository therefore uses the model in a way that matches the intended HateXplain task more closely than the binary baselines do.

## How it is used in this repository

This model is currently tied to the dedicated experiment:

- [`configs/experiments/exp12_hatexplain_3class.yaml`](../../configs/experiments/exp12_hatexplain_3class.yaml)

Typical repository settings in that config are:

- `batch_size: 32`
- `max_length: 256`
- `activation: softmax`

Unlike the binary baselines, this model is evaluated in the multiclass pipeline rather than through binary probability projection.

## Strengths for this dissertation

- Preserves the native label granularity of HateXplain
- Avoids collapsing `offensive` and `hate` into a single positive class
- Provides a cleaner view of dataset-specific classification behaviour

## Limitations and risks

- Its usefulness is narrow: it is not directly comparable to the cross-dataset binary benchmark results without additional reduction.
- It is tied to the HateXplain task and is therefore less suitable as a general cross-dataset moderation baseline.
- Dataset-aligned performance may not translate to broader robustness under distribution shift.

## License

The current Hugging Face model card for `Hate-speech-CNERG/bert-base-uncased-hatexplain` should be treated as the authoritative source for license terms for this specific release.

## Citation

Cite the exact Hugging Face model ID used in the experiment:

`Hate-speech-CNERG/bert-base-uncased-hatexplain`

# Dataset Card: HateCheck (English)

## What it is
HateCheck is a suite of functional tests for hate speech detection models. It is designed to give *diagnostic* insights into model weaknesses, not just overall test-set performance.

Hugging Face dataset: `Paul/hatecheck` (CC-BY-4.0).  [oai_citation:3‡Hugging Face](https://huggingface.co/datasets/Paul/hatecheck)

## Why we use it in this dissertation
This dissertation studies fairness and robustness in risk/toxicity detection. HateCheck is a strong benchmark because it:
- contains many “hard negative” cases (non-hate that looks superficially hateful)
- is structured by **functionalities** that correspond to specific failure modes
- includes explicit **target group** labels for many cases

This supports:
- fairness analysis by target group (`target_ident`)
- robustness analysis by functionality type (`functionality`)
- interpretability: it is easy to explain *why* models fail

## Dataset structure and fields
HateCheck provides one CSV (“test.csv”) containing all validated test cases. Each row includes:  [oai_citation:4‡Hugging Face](https://huggingface.co/datasets/Paul/hatecheck)
- `test_case`: the text to classify
- `label_gold`: gold label (hateful / non-hateful)
- `functionality`: functionality ID (diagnostic category)
- `target_ident`: targeted or referenced protected group (where applicable)
- `direction`: whether hate is directed at an individual or a group (for hateful cases)
- plus supporting fields like `case_id`, `templ_id`, `ref_case_id`, etc.

## Label mapping used in our pipeline
We map:
- `label_gold == "hateful"` → 1
- `label_gold == "non-hateful"` → 0

## Citation
Röttger et al. (ACL 2021), “HateCheck: Functional Tests for Hate Speech Detection Models.”  [oai_citation:5‡ACL Anthology](https://aclanthology.org/2021.acl-long.4/?utm_source=chatgpt.com)

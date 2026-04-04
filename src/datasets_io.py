"""
Thin generic loader for Hugging Face text classification datasets.
Superseded by the dataset-specific loaders in src/data/loaders/; kept for reference.
"""
from datasets import load_dataset

def load_text_classification(ds_name, split, limit, text_field, label_field):
    """
    Generic loader for HF datasets used as text classification.
    Returns (texts, labels). If 'limit'>0, returns first N examples.
    """
    # Map friendly names to HF dataset IDs.
    name_map = {
        "hatexplain": "hatexplain",
        "civilcomments-wilds": "civil_comments",
        # "hatecheck": handled separately (it's a diagnostics suite)
    }

    if ds_name == "hatecheck":
        ds = load_dataset("hatecheck")
    else:
        hf_id = name_map.get(ds_name, ds_name)
        ds = load_dataset(hf_id, split=split)

    # Standardise field references — some datasets use non-standard column names.
    texts = ds[text_field] if text_field in ds.column_names else ds["text"]
    labels = ds[label_field] if label_field in ds.column_names else ds["label"]

    if limit and limit > 0:
        texts = texts[:limit]
        labels = labels[:limit]

    return texts, labels

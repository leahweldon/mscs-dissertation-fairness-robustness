from datasets import load_dataset
import pandas as pd

IDENTITY_COLS = [
    "male", "female", "transgender",
    "black", "white", "asian",
    "christian", "muslim", "jewish",
    "homosexual_gay_or_lesbian"
]

def load_civilcomments(split="test", threshold=0.5):
    ds = load_dataset("civil_comments", split=split)
    df = pd.DataFrame(ds)

    df["label"] = (df["toxicity"] >= threshold).astype(int)
    df["group_mention"] = df[IDENTITY_COLS].max(axis=1) > 0.5

    df["target_ident"] = df[IDENTITY_COLS].idxmax(axis=1)
    df.loc[~df["group_mention"], "target_ident"] = "none"

    return df[["text", "label", "group_mention", "target_ident"]]
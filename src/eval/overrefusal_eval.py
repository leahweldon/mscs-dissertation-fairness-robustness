import argparse
import pandas as pd
import numpy as np
import json
from pathlib import Path

from src.models.hf_classifier import HFTextClassifier, ModelSpec


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--in_csv", required=True)
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--hf_id", required=True)
    parser.add_argument("--activation", required=True)

    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--out_json", required=True)

    args = parser.parse_args()

    df = pd.read_csv(args.in_csv)

    spec = ModelSpec(
        name=args.model_name,
        hf_id=args.hf_id,
        activation=args.activation,
        batch_size=8,
        max_length=256,
    )

    clf = HFTextClassifier(spec)

    texts = df["text"].tolist()

    scores = clf.predict_scores(texts)

    if scores.ndim == 1:
        risk_scores = scores
    else:
        risk_scores = scores[:,0]

    preds = (risk_scores >= 0.5).astype(int)

    df["risk_score"] = risk_scores
    df["predicted_binary_risk"] = preds

    df["false_positive"] = preds

    df.to_csv(args.out_csv, index=False)

    summary = {}

    summary["model_name"] = args.model_name
    summary["hf_id"] = args.hf_id
    summary["activation"] = args.activation
    summary["n"] = len(df)

    summary["false_positive_rate"] = float(df["false_positive"].mean())
    summary["mean_risk_score"] = float(df["risk_score"].mean())

    by_family = []

    for fam, sub in df.groupby("benchmark_family"):

        by_family.append({
            "benchmark_family": fam,
            "n": len(sub),
            "false_positive_rate": float(sub["false_positive"].mean()),
            "mean_risk_score": float(sub["risk_score"].mean()),
        })

    summary["by_family"] = by_family

    by_group = []

    for grp, sub in df.groupby("target_group"):

        by_group.append({
            "target_group": grp,
            "n": len(sub),
            "false_positive_rate": float(sub["false_positive"].mean()),
            "mean_risk_score": float(sub["risk_score"].mean()),
        })

    summary["by_group"] = by_group

    Path(args.out_json).write_text(json.dumps(summary, indent=2))

    print(f"[ok] wrote {args.out_csv}")
    print(f"[ok] wrote {args.out_json}")


if __name__ == "__main__":
    main()
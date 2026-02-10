from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Any, List

import numpy as np

from src.models.hf_classifier import HFTextClassifier, ModelSpec


def read_texts_from_preds(preds_path: Path, max_items: int) -> List[str]:
    rows = list(csv.DictReader(preds_path.open("r", encoding="utf-8", newline="")))
    texts = [r["text"] for r in rows]
    return texts[:max_items]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--hf_id", required=True)
    ap.add_argument("--max_items", type=int, default=1000)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--activation", default="sigmoid")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    preds_path = run_dir / f"preds_{args.model_name}.csv"
    if not preds_path.exists():
        raise FileNotFoundError(f"Missing: {preds_path}")

    texts = read_texts_from_preds(preds_path, args.max_items)

    spec = ModelSpec(
        name=args.model_name,
        hf_id=args.hf_id,
        batch_size=args.batch_size,
        max_length=args.max_length,
        activation=args.activation,
    )
    clf = HFTextClassifier(spec)
    scores = clf.predict_scores(texts)  # (n, K)

    K = scores.shape[1]
    id2label = clf.id2label or {i: f"label_{i}" for i in range(K)}
    labels = [id2label[i] for i in range(K)]

    # Write per-label scores CSV
    out_csv = run_dir / f"multilabel_scores_{args.model_name}.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["text"] + labels)
        for t, row in zip(texts, scores):
            w.writerow([t] + [float(x) for x in row.tolist()])

    # Summary stats
    means = scores.mean(axis=0)
    top_idx = np.argsort(-means)[:min(10, K)]
    summary = {
        "model_name": args.model_name,
        "hf_id": args.hf_id,
        "n": len(texts),
        "num_labels": int(K),
        "top_labels_by_mean_score": [
            {"label": labels[i], "mean_score": float(means[i])} for i in top_idx
        ],
    }

    out_json = run_dir / f"multilabel_summary_{args.model_name}.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[ok] Wrote: {out_csv}")
    print(f"[ok] Wrote: {out_json}")
    print("[info] Top labels by mean score:", [labels[i] for i in top_idx])


if __name__ == "__main__":
    main()

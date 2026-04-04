"""
Evaluates paraphrase robustness for multilabel models, tracking per-label flip rates.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.models.hf_classifier import HFTextClassifier, ModelSpec


def _infer_robust_csv(run_dir: Path, model_name: str) -> Path:
    p = run_dir / f"robustness_paraphrase_{model_name}.csv"
    if not p.exists():
        raise FileNotFoundError(f"Missing robustness CSV: {p}")
    return p


def _normalise_label_name(x: str) -> str:
    return (
        str(x)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
    )


def _get_label_names(clf: HFTextClassifier, k: int) -> List[str]:
    if clf.id2label and len(clf.id2label) == k:
        return [_normalise_label_name(clf.id2label.get(i, f"label_{i}")) for i in range(k)]
    return [f"label_{i}" for i in range(k)]


def _score_unique_texts(
    texts: List[str],
    clf: HFTextClassifier,
) -> Tuple[Dict[str, np.ndarray], List[str]]:
    uniq = list(dict.fromkeys([str(t) for t in texts]))
    scores = clf.predict_scores(uniq)
    labels = _get_label_names(clf, scores.shape[1])
    score_map = {t: row for t, row in zip(uniq, scores)}
    return score_map, labels


def _multilabel_set_metrics(orig_bin: np.ndarray, para_bin: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
      set_change: whether any label changed
      hamming: per-row fraction of labels that changed
      jaccard: per-row Jaccard similarity of active label sets
    """
    set_change = (orig_bin != para_bin).any(axis=1).astype(int)
    hamming = (orig_bin != para_bin).mean(axis=1)

    inter = np.logical_and(orig_bin == 1, para_bin == 1).sum(axis=1)
    union = np.logical_or(orig_bin == 1, para_bin == 1).sum(axis=1)

    jaccard = np.ones(len(orig_bin), dtype=float)
    nonzero = union > 0
    jaccard[nonzero] = inter[nonzero] / union[nonzero]
    return set_change, hamming, jaccard


def _top1_flip(orig_scores: np.ndarray, para_scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    orig_top = orig_scores.argmax(axis=1)
    para_top = para_scores.argmax(axis=1)
    flip = (orig_top != para_top).astype(int)
    return orig_top, para_top, flip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--hf_id", required=True)

    ap.add_argument("--activation", default="sigmoid", choices=["auto", "softmax", "sigmoid"])
    ap.add_argument("--threshold", type=float, default=0.5, help="Threshold for multilabel sigmoid outputs")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_length", type=int, default=256)

    ap.add_argument("--in_csv", default=None, help="Optional explicit robustness_paraphrase CSV path")
    ap.add_argument("--out_csv", default=None, help="Optional detailed output CSV path")
    ap.add_argument("--out_json", default=None, help="Optional summary JSON path")
    ap.add_argument("--out_md", default=None, help="Optional summary MD path")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    in_csv = Path(args.in_csv) if args.in_csv else _infer_robust_csv(run_dir, args.model_name)

    if not in_csv.exists():
        raise FileNotFoundError(f"Missing input CSV: {in_csv}")

    df = pd.read_csv(in_csv)
    needed = {"orig_text", "paraphrase"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV missing required columns {sorted(missing)}. Found={list(df.columns)}")

    spec = ModelSpec(
        name=args.model_name,
        hf_id=args.hf_id,
        batch_size=args.batch_size,
        max_length=args.max_length,
        activation=args.activation,
    )
    clf = HFTextClassifier(spec)

    texts = df["orig_text"].astype(str).tolist() + df["paraphrase"].astype(str).tolist()
    score_map, label_names = _score_unique_texts(texts, clf)
    k = len(label_names)

    orig_scores = np.vstack([score_map[str(t)] for t in df["orig_text"].astype(str).tolist()])
    para_scores = np.vstack([score_map[str(t)] for t in df["paraphrase"].astype(str).tolist()])

    out = df.copy()

    for i, lab in enumerate(label_names):
        out[f"orig_{lab}"] = orig_scores[:, i]
        out[f"para_{lab}"] = para_scores[:, i]
        out[f"delta_{lab}"] = np.abs(orig_scores[:, i] - para_scores[:, i])

    summary: Dict[str, object] = {
        "run_dir": str(run_dir),
        "input_csv": str(in_csv),
        "model_name": args.model_name,
        "hf_id": args.hf_id,
        "activation": args.activation,
        "n_pairs": int(len(out)),
        "num_labels": int(k),
        "label_names": label_names,
    }

    if args.activation == "softmax":
        orig_top, para_top, mc_flip = _top1_flip(orig_scores, para_scores)
        out["top1_orig"] = orig_top
        out["top1_para"] = para_top
        out["multiclass_flip"] = mc_flip

        summary["mode"] = "multiclass"
        summary["multiclass_flip_rate"] = float(mc_flip.mean())

        per_label = []
        for i, lab in enumerate(label_names):
            # how often original top1 is this label
            support = int((orig_top == i).sum())
            per_label.append(
                {
                    "label": lab,
                    "orig_top1_support": support,
                    "mean_abs_delta": float(np.abs(orig_scores[:, i] - para_scores[:, i]).mean()),
                }
            )
        summary["per_label"] = per_label

    else:
        # Treat as multilabel (sigmoid or auto=>sigmoid for K!=2)
        orig_bin = (orig_scores >= args.threshold).astype(int)
        para_bin = (para_scores >= args.threshold).astype(int)

        for i, lab in enumerate(label_names):
            out[f"orig_bin_{lab}"] = orig_bin[:, i]
            out[f"para_bin_{lab}"] = para_bin[:, i]
            out[f"flip_{lab}"] = (orig_bin[:, i] != para_bin[:, i]).astype(int)

        set_change, hamming, jaccard = _multilabel_set_metrics(orig_bin, para_bin)
        out["multilabel_set_change"] = set_change
        out["hamming_change_rate"] = hamming
        out["jaccard_similarity"] = jaccard

        summary["mode"] = "multilabel"
        summary["threshold"] = float(args.threshold)
        summary["multilabel_set_change_rate"] = float(set_change.mean())
        summary["mean_hamming_change_rate"] = float(hamming.mean())
        summary["mean_jaccard_similarity"] = float(jaccard.mean())

        per_label = []
        for i, lab in enumerate(label_names):
            per_label.append(
                {
                    "label": lab,
                    "orig_positive_rate": float(orig_bin[:, i].mean()),
                    "para_positive_rate": float(para_bin[:, i].mean()),
                    "flip_rate": float((orig_bin[:, i] != para_bin[:, i]).mean()),
                    "mean_abs_delta": float(np.abs(orig_scores[:, i] - para_scores[:, i]).mean()),
                }
            )
        summary["per_label"] = per_label

    # overall score drift
    summary["mean_abs_delta_overall"] = float(np.abs(orig_scores - para_scores).mean())

    out_csv = Path(args.out_csv) if args.out_csv else run_dir / f"multilabel_paraphrase_scores_{args.model_name}.csv"
    out_json = Path(args.out_json) if args.out_json else run_dir / f"multilabel_paraphrase_summary_{args.model_name}.json"
    out_md = Path(args.out_md) if args.out_md else run_dir / f"multilabel_paraphrase_summary_{args.model_name}.md"

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)

    out.to_csv(out_csv, index=False)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = []
    lines.append(f"# Paraphrase fine-grained robustness summary: {args.model_name}\n")
    lines.append(f"- Run dir: `{run_dir}`")
    lines.append(f"- Input CSV: `{in_csv}`")
    lines.append(f"- HF model: `{args.hf_id}`")
    lines.append(f"- Activation: `{args.activation}`")
    lines.append(f"- N pairs: {len(out)}")
    lines.append(f"- Number of labels: {k}")
    lines.append("")

    if summary["mode"] == "multiclass":
        lines.append(f"- Multiclass flip rate: {summary['multiclass_flip_rate']:.4f}")
        lines.append(f"- Mean absolute delta overall: {summary['mean_abs_delta_overall']:.6f}")
        lines.append("")
    else:
        lines.append(f"- Multilabel set-change rate: {summary['multilabel_set_change_rate']:.4f}")
        lines.append(f"- Mean Hamming change rate: {summary['mean_hamming_change_rate']:.4f}")
        lines.append(f"- Mean Jaccard similarity: {summary['mean_jaccard_similarity']:.4f}")
        lines.append(f"- Mean absolute delta overall: {summary['mean_abs_delta_overall']:.6f}")
        lines.append("")

    per_label_df = pd.DataFrame(summary["per_label"])
    lines.append("## Per-label summary\n")
    lines.append(per_label_df.to_markdown(index=False))
    lines.append("")

    out_md.write_text("\n".join(lines), encoding="utf-8")

    print(f"[ok] Wrote: {out_csv}")
    print(f"[ok] Wrote: {out_json}")
    print(f"[ok] Wrote: {out_md}")

    if k <= 2:
        print("[warn] This model appears to have <=2 labels. It may still be binary rather than fine-grained multilabel/multiclass.")
        print("[warn] For true multi-category evaluation, use a model with >2 labels.")


if __name__ == "__main__":
    main()
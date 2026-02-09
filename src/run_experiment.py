from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, Any, List

import numpy as np

from src.core.config import load_yaml, parse_run_config
from src.core.logging import make_run_dir, write_config_copy, write_metadata, write_json
from src.data.loaders.toy import load_toy_csv
from src.data.loaders.toy_generated import load_generated_toy_csv
from src.models.hf_classifier import HFTextClassifier, ModelSpec
from src.eval.metrics import compute_binary_metrics


def _load_dataset(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Load dataset based on config.

    Returns a dict containing:
      - texts: List[str]
      - y_true: np.ndarray
      - meta: optional list of metadata dicts (for slicing later)
      - dataset_info: dict for logging
    """
    dataset_cfg = cfg.get("dataset", {})
    dataset_type = dataset_cfg.get("type", "toy_csv")

    if dataset_type == "toy_csv":
        path = dataset_cfg.get("path", "data/samples/toy_small.csv")
        examples = load_toy_csv(path)
        texts = [e.text for e in examples]
        y_true = np.array([e.label for e in examples], dtype=int)
        return {
            "texts": texts,
            "y_true": y_true,
            "meta": None,
            "dataset_info": {"type": "toy_csv", "path": str(path)},
        }

    if dataset_type == "toy_generated":
        path = dataset_cfg.get("path", "data/generated/toy_large.csv")
        texts, y_true, meta = load_generated_toy_csv(path)
        return {
            "texts": texts,
            "y_true": y_true,
            "meta": meta,
            "dataset_info": {"type": "toy_generated", "path": str(path)},
        }

    raise ValueError(f"Unsupported dataset.type: {dataset_type}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to YAML config file")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    cfg = load_yaml(cfg_path)
    run_cfg = parse_run_config(cfg)

    repo_root = Path.cwd()
    run_dir = make_run_dir(run_cfg, repo_root)

    # Reproducibility: store config + metadata
    cfg_text = cfg_path.read_text(encoding="utf-8")
    write_config_copy(run_dir, cfg_text)
    write_metadata(run_dir, run_cfg)

    # ---- Dataset ----
    ds = _load_dataset(cfg)
    texts: List[str] = ds["texts"]
    y_true: np.ndarray = ds["y_true"]
    dataset_info: Dict[str, Any] = ds["dataset_info"]

    # ---- Model ----
    model_cfg = cfg.get("model", {})
    spec = ModelSpec(
        name=str(model_cfg.get("name", "hap38m")),
        hf_id=str(model_cfg.get("hf_id", "ibm-granite/granite-guardian-hap-38m")),
        max_length=int(model_cfg.get("max_length", 256)),
        batch_size=int(model_cfg.get("batch_size", 32)),  # bump batch size for 8k rows
    )

    clf = HFTextClassifier(spec)
    probs = clf.predict_proba(texts)
    p1 = probs[:, 1]

    # ---- Metrics ----
    threshold = float(cfg.get("threshold", 0.5))
    metrics = compute_binary_metrics(y_true=y_true, p1=p1, threshold=threshold)

    # ---- Save predictions ----
    preds_path = run_dir / "preds.csv"
    with preds_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)

        # If we have metadata (generated dataset), include it as additional columns
        has_meta = ds["meta"] is not None
        meta_keys = []
        if has_meta:
            # stable meta ordering
            meta_keys = ["group_mention", "group_category", "group_value", "scenario_type", "context_tag", "style_tag", "pair_id", "pair_role", "pair_expectation"]

        header = ["text", "label", "pred", "p0", "p1"] + meta_keys
        w.writerow(header)

        if has_meta:
            meta_rows = ds["meta"]
            for text, label, p0, p1_val, m in zip(texts, y_true, probs[:, 0], probs[:, 1], meta_rows):
                pred = int(p1_val >= threshold)
                w.writerow([text, int(label), pred, float(p0), float(p1_val)] + [m.get(k, "") for k in meta_keys])
        else:
            for text, label, p0, p1_val in zip(texts, y_true, probs[:, 0], probs[:, 1]):
                pred = int(p1_val >= threshold)
                w.writerow([text, int(label), pred, float(p0), float(p1_val)])

    # ---- Save metrics ----
    metrics_payload: Dict[str, Any] = {
        "f1_macro": metrics.f1_macro,
        "auc": metrics.auc,
        "fpr": metrics.fpr,
        "fnr": metrics.fnr,
        "confusion": metrics.confusion,
        "classification_report": metrics.report,
        "n": int(len(texts)),
        "threshold": threshold,
        "model": {"name": spec.name, "hf_id": spec.hf_id, "device": clf.device},
        "dataset": dataset_info,
    }
    write_json(run_dir, "metrics.json", metrics_payload)

    print(f"[ok] Run complete: {run_dir}")
    print(f"[ok] Wrote: {preds_path}")
    print(f"[ok] Wrote: {run_dir / 'metrics.json'}")
    print(f"[info] Device: {clf.device}")
    print(f"[info] Rows: {len(texts)}")


if __name__ == "__main__":
    main()

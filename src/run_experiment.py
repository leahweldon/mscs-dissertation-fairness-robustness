from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, Any, List, Optional

import numpy as np

from src.core.config import load_yaml, parse_run_config
from src.core.logging import make_run_dir, write_config_copy, write_metadata, write_json
from src.data.loaders.toy import load_toy_csv
from src.data.loaders.toy_generated import load_generated_toy_csv
from src.models.hf_classifier import HFTextClassifier, ModelSpec
from src.eval.metrics import compute_binary_metrics
from src.viz.compare import write_comparison_json, plot_model_comparison


def _load_dataset(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Load dataset based on config.

    Returns:
      - texts: List[str]
      - y_true: np.ndarray
      - meta: optional list of metadata dicts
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


def _run_one_model(
    run_dir: Path,
    texts: List[str],
    y_true: np.ndarray,
    meta: Optional[List[Dict[str, str]]],
    dataset_info: Dict[str, Any],
    model_cfg: Dict[str, Any],
    threshold: float,
) -> Dict[str, Any]:
    """
    Run one Hugging Face model and save outputs into run_dir.

    Returns a dict with key metrics for comparison.
    """
    spec = ModelSpec(
        name=str(model_cfg.get("name", "model")),
        hf_id=str(model_cfg.get("hf_id")),
        max_length=int(model_cfg.get("max_length", 256)),
        batch_size=int(model_cfg.get("batch_size", 32)),
    )

    clf = HFTextClassifier(spec)
    probs = clf.predict_proba(texts)
    p1 = probs[:, 1]

    metrics = compute_binary_metrics(y_true=y_true, p1=p1, threshold=threshold)

    # Save per-model predictions
    preds_path = run_dir / f"preds_{spec.name}.csv"
    with preds_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)

        meta_keys = []
        if meta is not None:
            meta_keys = ["group_mention", "group_category", "group_value", "scenario_type", "context_tag", "style_tag", "pair_id", "pair_role", "pair_expectation"]

        header = ["text", "label", "pred", "p0", "p1"] + meta_keys
        w.writerow(header)

        if meta is not None:
            for text, label, p0, p1_val, m in zip(texts, y_true, probs[:, 0], probs[:, 1], meta):
                pred = int(p1_val >= threshold)
                w.writerow([text, int(label), pred, float(p0), float(p1_val)] + [m.get(k, "") for k in meta_keys])
        else:
            for text, label, p0, p1_val in zip(texts, y_true, probs[:, 0], probs[:, 1]):
                pred = int(p1_val >= threshold)
                w.writerow([text, int(label), pred, float(p0), float(p1_val)])

    # Save per-model metrics
    metrics_payload: Dict[str, Any] = {
        "model_name": spec.name,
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
    write_json(run_dir, f"metrics_{spec.name}.json", metrics_payload)

    return {
        "model_name": spec.name,
        "hf_id": spec.hf_id,
        "device": clf.device,
        "f1_macro": metrics.f1_macro,
        "auc": metrics.auc,
        "fpr": metrics.fpr,
        "fnr": metrics.fnr,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to YAML config file")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    cfg = load_yaml(cfg_path)
    run_cfg = parse_run_config(cfg)

    repo_root = Path.cwd()
    run_dir = make_run_dir(run_cfg, repo_root)

    # Save config + metadata for traceability
    cfg_text = cfg_path.read_text(encoding="utf-8")
    write_config_copy(run_dir, cfg_text)
    write_metadata(run_dir, run_cfg)

    # Load dataset once
    ds = _load_dataset(cfg)
    texts: List[str] = ds["texts"]
    y_true: np.ndarray = ds["y_true"]
    meta = ds["meta"]
    dataset_info: Dict[str, Any] = ds["dataset_info"]

    threshold = float(cfg.get("threshold", 0.5))

    # Backward-compatible: support either `model` or `models`
    models_cfg = cfg.get("models")
    if models_cfg is None:
        # Single model mode
        model_cfg = cfg.get("model", {})
        if "hf_id" not in model_cfg:
            raise ValueError("Config must include model.hf_id (single model) or models: [...] (multi-model)")
        models_cfg = [model_cfg]

    model_metrics: List[Dict[str, Any]] = []
    for mcfg in models_cfg:
        if "hf_id" not in mcfg or "name" not in mcfg:
            raise ValueError("Each model entry must include `name` and `hf_id`")
        print(f"[info] Running model: {mcfg['name']} ({mcfg['hf_id']})")
        model_metrics.append(
            _run_one_model(
                run_dir=run_dir,
                texts=texts,
                y_true=y_true,
                meta=meta,
                dataset_info=dataset_info,
                model_cfg=mcfg,
                threshold=threshold,
            )
        )

    # Save comparison artifacts when multiple models are run
    if len(model_metrics) >= 2:
        comp_payload = {
            "experiment_name": run_cfg.experiment_name,
            "dataset": dataset_info,
            "threshold": threshold,
            "models": model_metrics,
        }
        comp_json = write_comparison_json(run_dir, comp_payload)
        comp_png = plot_model_comparison(run_dir, model_metrics)
        print(f"[ok] Wrote: {comp_json}")
        print(f"[ok] Wrote: {comp_png}")

    print(f"[ok] Run complete: {run_dir}")
    print(f"[info] Rows: {len(texts)}")


if __name__ == "__main__":
    main()

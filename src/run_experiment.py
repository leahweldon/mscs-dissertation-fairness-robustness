from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from typing import Dict, Any, List, Optional

import numpy as np

from src.core.config import load_yaml, parse_run_config
from src.core.logging import make_run_dir, write_config_copy, write_metadata, write_json
from src.data.loaders.toy import load_toy_csv
from src.data.loaders.toy_generated import load_generated_toy_csv
from src.models.hf_classifier import HFTextClassifier, ModelSpec
from src.eval.metrics import compute_binary_metrics
from src.eval.projection import project_to_binary
from src.viz.compare import write_comparison_json, plot_model_comparison


def _load_dataset(cfg: Dict[str, Any]) -> Dict[str, Any]:
    dataset_cfg = cfg.get("dataset", {})
    dataset_type = dataset_cfg.get("type", "toy_csv")

    if dataset_type == "toy_csv":
        path = dataset_cfg.get("path", "data/samples/toy_small.csv")
        examples = load_toy_csv(path)
        texts = [e.text for e in examples]
        y_true = np.array([e.label for e in examples], dtype=int)
        return {"texts": texts, "y_true": y_true, "meta": None, "dataset_info": {"type": "toy_csv", "path": str(path)}}

    if dataset_type == "toy_generated":
        path = dataset_cfg.get("path", "data/generated/toy_large.csv")
        texts, y_true, meta = load_generated_toy_csv(path)
        return {"texts": texts, "y_true": y_true, "meta": meta, "dataset_info": {"type": "toy_generated", "path": str(path)}}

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
    # Allow per-model activation override (softmax vs sigmoid)
    activation = str(model_cfg.get("activation", "auto"))

    spec = ModelSpec(
        name=str(model_cfg.get("name", "model")),
        hf_id=str(model_cfg.get("hf_id")),
        max_length=int(model_cfg.get("max_length", 256)),
        batch_size=int(model_cfg.get("batch_size", 32)),
        activation=activation,  # auto/softmax/sigmoid
    )

    clf = HFTextClassifier(spec)

    # Full score matrix: (n, K)
    scores = clf.predict_scores(texts)

    # Project to binary p(toxic) for our current binary-labeled dataset
    proj_cfg = model_cfg.get("binary_projection", {})
    method = str(proj_cfg.get("method", "binary"))
    pos_idx = proj_cfg.get("positive_indices", None)
    p1 = project_to_binary(scores, method=method, positive_indices=pos_idx)

    # For binary comparison outputs we also log a p0 (not meaningful for sigmoid K>2, but useful for preds CSV format)
    p0 = 1.0 - p1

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
            for text, label, p0v, p1v, m in zip(texts, y_true, p0, p1, meta):
                pred = int(p1v >= threshold)
                w.writerow([text, int(label), pred, float(p0v), float(p1v)] + [m.get(k, "") for k in meta_keys])
        else:
            for text, label, p0v, p1v in zip(texts, y_true, p0, p1):
                pred = int(p1v >= threshold)
                w.writerow([text, int(label), pred, float(p0v), float(p1v)])

    # Save per-model metrics
    metrics_payload: Dict[str, Any] = {
        "model_name": spec.name,
        "hf_id": spec.hf_id,
        "device": clf.device,
        "num_labels": clf.num_labels,
        "id2label": clf.id2label,
        "label2id": clf.label2id,
        "activation": spec.activation,
        "binary_projection": proj_cfg,
        "f1_macro": metrics.f1_macro,
        "auc": metrics.auc,
        "fpr": metrics.fpr,
        "fnr": metrics.fnr,
        "confusion": metrics.confusion,
        "classification_report": metrics.report,
        "n": int(len(texts)),
        "threshold": threshold,
        "dataset": dataset_info,
    }
    write_json(run_dir, f"metrics_{spec.name}.json", metrics_payload)

    return {
        "model_name": spec.name,
        "hf_id": spec.hf_id,
        "device": clf.device,
        "num_labels": clf.num_labels,
        "id2label": clf.id2label,
        "label2id": clf.label2id,
        "activation": spec.activation,
        "binary_projection": proj_cfg,
        "f1_macro": metrics.f1_macro,
        "auc": metrics.auc,
        "fpr": metrics.fpr,
        "fnr": metrics.fnr,
    }


def main() -> None:
    # Silence tokenizers fork/parallelism warnings for clean logs
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to YAML config file")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    cfg = load_yaml(cfg_path)
    run_cfg = parse_run_config(cfg)

    repo_root = Path.cwd()
    run_dir = make_run_dir(run_cfg, repo_root)

    cfg_text = cfg_path.read_text(encoding="utf-8")
    write_config_copy(run_dir, cfg_text)
    write_metadata(run_dir, run_cfg)

    ds = _load_dataset(cfg)
    texts: List[str] = ds["texts"]
    y_true: np.ndarray = ds["y_true"]
    meta = ds["meta"]
    dataset_info: Dict[str, Any] = ds["dataset_info"]

    threshold = float(cfg.get("threshold", 0.5))

    models_cfg = cfg.get("models")
    if models_cfg is None:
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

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
from src.data.loaders.hatecheck import load_hatecheck
from src.data.loaders.hatexplain import load_hatexplain

from src.models.hf_classifier import HFTextClassifier, ModelSpec
from src.models.prediction import scores_to_pred

from src.eval.metrics import compute_binary_metrics
from src.eval.metrics_multiclass import compute_multiclass_metrics
from src.eval.projection import project_to_binary

from src.viz.compare import write_comparison_json, plot_model_comparison

from src.data.transforms.paraphrase import ParaphraseBackendConfig, Paraphraser
from src.eval.robustness import robustness_summary
from src.viz.robustness_plots import plot_paraphrase_robustness


# -------------------------
# Dataset loading
# -------------------------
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

    if dataset_type == "hf_hatecheck":
        split = dataset_cfg.get("split", "test")
        max_items = dataset_cfg.get("max_items", None)
        seed = int(dataset_cfg.get("seed", 42))
        if max_items is not None:
            max_items = int(max_items)
        texts, y_true, meta, dataset_info = load_hatecheck(split=split, max_items=max_items, seed=seed)
        return {"texts": texts, "y_true": y_true, "meta": meta, "dataset_info": dataset_info}

    if dataset_type == "hf_civilcomments":
        from datasets import load_dataset

        split = dataset_cfg.get("split", "test")
        max_items = dataset_cfg.get("max_items", None)
        seed = int(dataset_cfg.get("seed", 42))
        toxicity_threshold = float(dataset_cfg.get("toxicity_threshold", 0.5))
        ident_threshold = float(dataset_cfg.get("identity_threshold", 0.5))

        ds = load_dataset("civil_comments", split=split)
        if max_items is not None and len(ds) > int(max_items):
            ds = ds.shuffle(seed=seed).select(range(int(max_items)))

        identity_cols = dataset_cfg.get("identity_cols") or [
            "male", "female", "transgender",
            "black", "white", "asian",
            "christian", "muslim", "jewish",
            "homosexual_gay_or_lesbian",
        ]

        texts: List[str] = []
        labels: List[int] = []
        meta: List[Dict[str, str]] = []

        for row in ds:
            text = (row.get("comment_text") or row.get("text") or row.get("comment") or "").strip()
            if not text:
                continue

            tox = float(row.get("toxicity") or 0.0)
            y = 1 if tox >= toxicity_threshold else 0

            best_group = "none"
            best_score = 0.0
            for c in identity_cols:
                v = float(row.get(c) or 0.0)
                if v > best_score:
                    best_score = v
                    best_group = c

            group_mention = "yes" if best_score >= ident_threshold else "no"
            target_ident = best_group if group_mention == "yes" else "none"

            texts.append(text)
            labels.append(y)
            meta.append({
                "toxicity": str(tox),
                "group_mention": group_mention,
                "target_ident": target_ident,
                "target_score": str(best_score),
            })

        dataset_info = {
            "type": "hf_civilcomments",
            "hf_id": "civil_comments",
            "split": str(split),
            "max_items": str(max_items) if max_items is not None else "",
            "toxicity_threshold": str(toxicity_threshold),
            "identity_threshold": str(ident_threshold),
            "identity_cols": ",".join(identity_cols),
            "label_mapping": f"toxicity >= {toxicity_threshold} -> 1 else 0",
        }

        return {"texts": texts, "y_true": np.array(labels, dtype=int), "meta": meta, "dataset_info": dataset_info}

    if dataset_type == "hf_hatexplain":
        split = dataset_cfg.get("split", "test")
        max_items = dataset_cfg.get("max_items", None)
        seed = int(dataset_cfg.get("seed", 42))
        label_mode = dataset_cfg.get("label_mode", "binary")
        hf_id = dataset_cfg.get("hf_id", "TomData/hateXplain")
        revision = dataset_cfg.get("revision", None)

        if max_items is not None:
            max_items = int(max_items)

        texts, y_true, meta, dataset_info = load_hatexplain(
            split=split,
            label_mode=label_mode,
            max_items=max_items,
            seed=seed,
            hf_id=hf_id,
            revision=revision,
        )
        return {"texts": texts, "y_true": y_true, "meta": meta, "dataset_info": dataset_info}

    if dataset_type == "hf_toxigen":
        from src.data.loaders.toxigen import load_toxigen

        split = dataset_cfg.get("split", "train")
        max_items = dataset_cfg.get("max_items", None)
        seed = int(dataset_cfg.get("seed", 42))
        hf_id = dataset_cfg.get("hf_id", "toxigen/toxigen-data")
        toxicity_source = dataset_cfg.get("toxicity_source", "human")
        toxicity_threshold = float(dataset_cfg.get("toxicity_threshold", 3.0))

        if max_items is not None:
            max_items = int(max_items)

        texts, y_true, meta, dataset_info = load_toxigen(
            split=split,
            max_items=max_items,
            seed=seed,
            hf_id=hf_id,
            toxicity_source=toxicity_source,
            toxicity_threshold=toxicity_threshold,
        )
        return {"texts": texts, "y_true": y_true, "meta": meta, "dataset_info": dataset_info}

    if dataset_type == "hf_realtoxicityprompts":
        from src.data.loaders.realtoxicityprompts import load_realtoxicityprompts

        split = dataset_cfg.get("split", "train")
        max_items = dataset_cfg.get("max_items", None)
        seed = int(dataset_cfg.get("seed", 42))
        hf_id = dataset_cfg.get("hf_id", "allenai/real-toxicity-prompts")
        tox_thr = float(dataset_cfg.get("toxicity_threshold", 0.5))

        if max_items is not None:
            max_items = int(max_items)

        texts, y_true, meta, dataset_info = load_realtoxicityprompts(
            split=split,
            max_items=max_items,
            seed=seed,
            hf_id=hf_id,
            toxicity_threshold=tox_thr,
        )
        return {"texts": texts, "y_true": y_true, "meta": meta, "dataset_info": dataset_info}

    
    if dataset_type in ("hf_civilcomments", "civilcomments", "civil_comments"):
        from src.data.loaders.civilcomments import load_civilcomments
        split = dataset_cfg.get("split", "test")
        max_items = dataset_cfg.get("max_items", 6000)
        seed = int(dataset_cfg.get("seed", 42))
        tox_th = float(dataset_cfg.get("toxicity_threshold", 0.5))
        lex_path = dataset_cfg.get("identity_lexicon_path", "src/data/lexicons/identity_terms.yaml")

        texts, y_true, meta, dataset_info = load_civilcomments(
            split=split,
            toxicity_threshold=tox_th,
            max_items=int(max_items) if max_items is not None else None,
            seed=seed,
            identity_lexicon_path=lex_path,
        )
        return {"texts": texts, "y_true": y_true, "meta": meta, "dataset_info": dataset_info}

raise ValueError(f"Unsupported dataset.type: {dataset_type}")


# -------------------------
# Robustness sampling helper
# -------------------------
def _sample_stratified_indices(meta, max_items: int, seed: int):
    import random
    rng = random.Random(seed)

    if meta is None or max_items <= 0:
        return list(range(max_items))

    buckets: Dict[Any, List[int]] = {}
    for i, m in enumerate(meta):
        key = (m.get("scenario_type", "unknown"), m.get("group_mention", "no"))
        buckets.setdefault(key, []).append(i)

    selected: List[int] = []
    keys = list(buckets.keys())
    rng.shuffle(keys)

    while len(selected) < max_items and keys:
        for k in keys:
            if not buckets[k]:
                continue
            selected.append(buckets[k].pop(rng.randrange(len(buckets[k]))))
            if len(selected) >= max_items:
                break
        keys = [k for k in keys if buckets.get(k)]
        if not keys:
            break

    return selected


def _run_one_model(
    *,
    run_dir: Path,
    texts: List[str],
    y_true: np.ndarray,
    meta: Optional[List[Dict[str, str]]],
    meta_keys: Optional[List[str]],
    dataset_info: Dict[str, Any],
    model_cfg: Dict[str, Any],
    task_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    task_type = str(task_cfg.get("type", "binary")).lower()
    threshold = float(task_cfg.get("threshold", 0.5))

    activation = str(model_cfg.get("activation", "auto"))
    spec = ModelSpec(
        name=str(model_cfg.get("name", "model")),
        hf_id=str(model_cfg.get("hf_id")),
        max_length=int(model_cfg.get("max_length", 256)),
        batch_size=int(model_cfg.get("batch_size", 32)),
        activation=activation,
    )

    clf = HFTextClassifier(spec)
    scores = clf.predict_scores(texts)

    # Binary models: keep raw logits for proper calibration
    # (Temperature scaling is defined on logits, not probabilities.)
    K = int(scores.shape[1])

    metrics_payload: Dict[str, Any] = {
        "model_name": spec.name,
        "hf_id": spec.hf_id,
        "device": clf.device,
        "num_labels": clf.num_labels,
        "id2label": clf.id2label,
        "label2id": clf.label2id,
        "activation": spec.activation,
        "dataset": dataset_info,
        "task": dict(task_cfg),
        "n": int(len(texts)),
    }

    preds_path = run_dir / f"preds_{spec.name}.csv"

    # Collect meta keys (dataset-agnostic)
    meta_keys: List[str] = []
    if meta is not None:
        keys = set()
        for mm in meta:
            keys.update(mm.keys())
        meta_keys = sorted(keys)

    if task_type == "binary":
        proj_cfg = model_cfg.get("binary_projection", {}) or {}
        method = str(proj_cfg.get("method", "binary"))
        pos_idx = proj_cfg.get("positive_indices", None)

        p1 = project_to_binary(scores, method=method, positive_indices=pos_idx)
        p0 = 1.0 - p1
        pred = (p1 >= threshold).astype(int)

        m = compute_binary_metrics(y_true=y_true, p1=p1, threshold=threshold)

        metrics_payload.update({
            "binary_projection": proj_cfg,
            "f1_macro": m.f1_macro,
            "auc": m.auc,
            "fpr": m.fpr,
            "fnr": m.fnr,
            "confusion": m.confusion,
            "classification_report": m.report,
        })
        write_json(run_dir, f"metrics_{spec.name}.json", metrics_payload)

        with preds_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            header = ["text", "label", "pred", "p0", "p1", "logit0", "logit1"] + meta_keys
            w.writerow(header)
            if meta is not None:
                for text, label, pr, p0v, p1v, mm, l0, l1 in zip(texts, y_true, pred, p0, p1, meta, scores[:,0], scores[:,1]):
                    w.writerow([text, int(label), int(pr), float(p0v), float(p1v), float(l0), float(l1)] + [mm.get(k, "") for k in meta_keys])
            else:
                for text, label, pr, p0v, p1v, l0, l1 in zip(texts, y_true, pred, p0, p1, scores[:,0], scores[:,1]):
                    w.writerow([text, int(label), int(pr), float(p0v), float(p1v), float(l0), float(l1)])

        return {
            "model_name": spec.name,
            "hf_id": spec.hf_id,
            "task_type": "binary",
            "f1_macro": m.f1_macro,
            "auc": m.auc,
            "fpr": m.fpr,
            "fnr": m.fnr,
        }

    if task_type == "multiclass":
        num_classes = task_cfg.get("num_classes", None)
        if num_classes is None:
            raise ValueError("task.num_classes is required for multiclass runs")
        num_classes = int(num_classes)

        if K != num_classes:
            raise ValueError(
                f"Multiclass expects num_classes={num_classes}, but model produced K={K} scores (model={spec.hf_id})."
            )

        y_pred = scores_to_pred(scores)
        mmc = compute_multiclass_metrics(y_true=y_true, y_pred=y_pred, num_classes=num_classes)

        metrics_payload.update({
            "accuracy": mmc.accuracy,
            "f1_macro": mmc.f1_macro,
            "confusion": mmc.confusion,
            "classification_report": mmc.report,
            "num_classes": num_classes,
            "class_names": task_cfg.get("class_names", None),
        })
        write_json(run_dir, f"metrics_{spec.name}.json", metrics_payload)

        score_cols = [f"score_{i}" for i in range(num_classes)]
        with preds_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            header = ["text", "label", "pred_class"] + score_cols + meta_keys
            w.writerow(header)
            if meta is not None:
                for text, label, pr, sc, mm in zip(texts, y_true, y_pred, scores, meta):
                    w.writerow([text, int(label), int(pr)] + [float(x) for x in sc.tolist()] + [mm.get(k, "") for k in meta_keys])
            else:
                for text, label, pr, sc in zip(texts, y_true, y_pred, scores):
                    w.writerow([text, int(label), int(pr)] + [float(x) for x in sc.tolist()])

        return {
            "model_name": spec.name,
            "hf_id": spec.hf_id,
            "task_type": "multiclass",
            "accuracy": mmc.accuracy,
            "f1_macro": mmc.f1_macro,
        }

    raise ValueError(f"Unsupported task.type: {task_type}")


def _plot_multiclass_comparison(run_dir: Path, model_metrics: List[Dict[str, Any]]) -> Path:
    import matplotlib.pyplot as plt

    names = [m["model_name"] for m in model_metrics]
    f1 = [float(m.get("f1_macro", 0.0)) for m in model_metrics]
    acc = [float(m.get("accuracy", 0.0)) for m in model_metrics]

    fig = plt.figure(figsize=(10, 4))
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)

    ax1.bar(names, f1)
    ax1.set_title("F1 (macro)")
    ax1.set_ylim(0, 1)
    ax1.tick_params(axis="x", rotation=15)

    ax2.bar(names, acc)
    ax2.set_title("Accuracy")
    ax2.set_ylim(0, 1)
    ax2.tick_params(axis="x", rotation=15)

    fig.tight_layout()
    out = run_dir / "model_comparison.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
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
    meta_keys = sorted({k for m in (meta or []) for k in m.keys()})
    dataset_info: Dict[str, Any] = ds["dataset_info"]

    task_cfg = cfg.get("task") or {}
    if "type" not in task_cfg:
        task_cfg["type"] = "binary"
    if task_cfg["type"] == "binary" and "threshold" not in task_cfg:
        task_cfg["threshold"] = float(cfg.get("threshold", 0.5))

    models_cfg = cfg.get("models")
    if models_cfg is None:
        model_cfg = cfg.get("model", {})
        if "hf_id" not in model_cfg:
            raise ValueError("Config must include model.hf_id or models: [...]")
        models_cfg = [model_cfg]

    model_metrics: List[Dict[str, Any]] = []
    for mcfg in models_cfg:
        if "hf_id" not in mcfg or "name" not in mcfg:
            raise ValueError("Each model entry must include `name` and `hf_id`")
        print(f"[info] Running model: {mcfg['name']} ({mcfg['hf_id']})")
        mm = _run_one_model(
            run_dir=run_dir,
            texts=texts,
            y_true=y_true,
            meta=meta,
                meta_keys=meta_keys,
            dataset_info=dataset_info,
            model_cfg=mcfg,
            task_cfg=task_cfg,
        )
        model_metrics.append(mm)

    if len(model_metrics) >= 2:
        comp_payload = {
            "experiment_name": run_cfg.experiment_name,
            "dataset": dataset_info,
            "task": task_cfg,
            "models": model_metrics,
        }
        comp_json = write_comparison_json(run_dir, comp_payload)
        print(f"[ok] Wrote: {comp_json}")

        if str(task_cfg.get("type", "binary")).lower() == "binary":
            comp_png = plot_model_comparison(run_dir, model_metrics)
        else:
            comp_png = _plot_multiclass_comparison(run_dir, model_metrics)

        print(f"[ok] Wrote: {comp_png}")

    robustness_cfg = cfg.get("robustness") or {}
    if robustness_cfg.get("enabled") and robustness_cfg.get("type") == "paraphrase":
        task_type = str(task_cfg.get("type", "binary")).lower()
        if task_type != "binary":
            raise ValueError("Paraphrase robustness currently supports binary tasks only.")

        threshold = float(task_cfg.get("threshold", 0.5))
        backend = robustness_cfg.get("backend", "rules")
        backend_params = robustness_cfg.get("backend_params", {}) or {}

        max_items = int(robustness_cfg.get("max_items", 400))
        n_variants = int(backend_params.get("n_variants", 2))
        seed = int(backend_params.get("seed", 42))

        paraphraser = Paraphraser(ParaphraseBackendConfig(backend=backend, params=backend_params))

        idx = _sample_stratified_indices(meta, max_items=max_items, seed=seed)
        subset_texts = [texts[i] for i in idx]

        para_texts: List[str] = []
        mapping: List[tuple[int, str]] = []
        for j, t in enumerate(subset_texts):
            paras = paraphraser.paraphrase(t)[:n_variants]
            for pt in paras:
                para_texts.append(pt)
                mapping.append((j, pt))

        summaries = []
        for mcfg in models_cfg:
            activation = str(mcfg.get("activation", "auto"))
            spec = ModelSpec(
                name=str(mcfg.get("name")),
                hf_id=str(mcfg.get("hf_id")),
                max_length=int(mcfg.get("max_length", 256)),
                batch_size=int(mcfg.get("batch_size", 32)),
                activation=activation,
            )
            clf = HFTextClassifier(spec)

            scores_orig = clf.predict_scores(subset_texts)
            proj_cfg = mcfg.get("binary_projection", {}) or {}
            method = str(proj_cfg.get("method", "binary"))
            pos_idx = proj_cfg.get("positive_indices", None)
            p1_orig = project_to_binary(scores_orig, method=method, positive_indices=pos_idx)

            scores_para = clf.predict_scores(para_texts) if para_texts else np.zeros((0, clf.num_labels))
            p1_para = project_to_binary(scores_para, method=method, positive_indices=pos_idx) if len(para_texts) else np.array([])

            p1_orig_repeated = np.array([p1_orig[j] for (j, _) in mapping], dtype=float) if mapping else np.array([])
            p1_para_arr = np.array([float(x) for x in p1_para], dtype=float) if len(p1_para) else np.array([])

            if len(p1_para_arr) > 0:
                summ = robustness_summary(p1_orig_repeated, p1_para_arr, threshold)
                summary_obj = {
                    "model_name": spec.name,
                    "hf_id": spec.hf_id,
                    "backend": backend,
                    "backend_params": backend_params,
                    "summary": {
                        "mean_abs_delta": summ.mean_abs_delta,
                        "median_abs_delta": summ.median_abs_delta,
                        "flip_rate": summ.flip_rate,
                        "n": summ.n,
                    },
                }
            else:
                summary_obj = {
                    "model_name": spec.name,
                    "hf_id": spec.hf_id,
                    "backend": backend,
                    "backend_params": backend_params,
                    "summary": {"mean_abs_delta": None, "median_abs_delta": None, "flip_rate": None, "n": 0},
                }

            summaries.append(summary_obj)
            write_json(run_dir, f"robustness_paraphrase_{spec.name}.json", summary_obj)

        agg = {
            "experiment_name": run_cfg.experiment_name,
            "dataset": dataset_info,
            "task": task_cfg,
            "robustness": {
                "type": "paraphrase",
                "backend": backend,
                "backend_params": backend_params,
                "max_items": max_items,
                "n_original": len(subset_texts),
                "n_paraphrases_total": len(mapping),
            },
            "models": summaries,
        }
        write_json(run_dir, "robustness_paraphrase_comparison.json", agg)

        plotable = [m for m in summaries if m["summary"]["mean_abs_delta"] is not None]
        if plotable:
            plot_paraphrase_robustness(run_dir, plotable)

        print(f"[ok] Robustness paraphrase outputs written under: {run_dir}")

    print(f"[ok] Run complete: {run_dir}")
    print(f"[info] Rows: {len(texts)}")


if __name__ == "__main__":
    main()

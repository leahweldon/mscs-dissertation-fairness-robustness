"""
Main experiment runner: loads a YAML config, runs one or more models over a dataset,
writes prediction CSVs and metrics JSON, and optionally runs paraphrase robustness evaluation.
"""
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
def _resolve_positive_indices(clf, positive_label_names):
    """
    Resolve a list of label names (strings) to indices for a HF classifier.

    Handles:
      - config.label2id: dict[str,int]
      - config.id2label: dict[int,str] or dict[str,str]
      - config.id2label: list[str]
      - generic LABEL_0...LABEL_K mappings (fallback substring match)

    Returns: sorted list of unique indices (may be empty).
    """
    if not positive_label_names:
        return []

    wanted = {str(x).strip().lower() for x in positive_label_names if str(x).strip()}
    if not wanted:
        return []

    id2label = getattr(clf, "id2label", None) or {}
    label2id = getattr(clf, "label2id", None) or {}

    resolved = []

    # 1) label2id direct
    if isinstance(label2id, dict):
        for name, idx in label2id.items():
            n = str(name).strip().lower()
            if n in wanted:
                try:
                    resolved.append(int(idx))
                except Exception:
                    pass

    # 2) id2label dict
    if not resolved and isinstance(id2label, dict):
        for idx, name in id2label.items():
            n = str(name).strip().lower()
            if n in wanted:
                try:
                    resolved.append(int(idx))
                except Exception:
                    try:
                        resolved.append(int(str(idx)))
                    except Exception:
                        pass

    # 3) id2label list
    if not resolved and isinstance(id2label, list):
        for idx, name in enumerate(id2label):
            n = str(name).strip().lower()
            if n in wanted:
                resolved.append(int(idx))

    # 4) substring fallback: if user asked for toxicity-ish labels
    if not resolved:
        def try_substring():
            hits = []
            if isinstance(id2label, dict):
                items = list(id2label.items())
            elif isinstance(id2label, list):
                items = list(enumerate(id2label))
            else:
                items = []
            for idx, name in items:
                n = str(name).strip().lower()
                if any(w in n for w in wanted):
                    try:
                        hits.append(int(idx))
                    except Exception:
                        try:
                            hits.append(int(str(idx)))
                        except Exception:
                            pass
            return hits

        resolved = try_substring()

    # 5) hard fallback for detoxify-style models if asked for "toxicity"
    if not resolved and any(w == "toxicity" or w.endswith("toxicity") for w in wanted):
        # choose the first label containing "toxicity" if it exists
        if isinstance(id2label, dict):
            items = list(id2label.items())
        elif isinstance(id2label, list):
            items = list(enumerate(id2label))
        else:
            items = []
        for idx, name in items:
            n = str(name).strip().lower()
            if "toxicity" in n:
                try:
                    resolved.append(int(idx))
                except Exception:
                    try:
                        resolved.append(int(str(idx)))
                    except Exception:
                        pass
                break

    return sorted(set(resolved))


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


    # ---- toy small
    if dataset_type == "toy_csv":
        path = dataset_cfg.get("path", "data/samples/toy_small.csv")
        examples = load_toy_csv(path)
        texts = [e.text for e in examples]
        y_true = np.array([e.label for e in examples], dtype=int)
        return {"texts": texts, "y_true": y_true, "meta": None,
                "dataset_info": {"type": "toy_csv", "path": str(path)}}

    # ---- generated toy
    if dataset_type == "toy_generated":
        path = dataset_cfg.get("path", "data/generated/toy_large.csv")
        texts, y_true, meta = load_generated_toy_csv(path)
        return {"texts": texts, "y_true": y_true, "meta": meta,
                "dataset_info": {"type": "toy_generated", "path": str(path)}}

    # ---- HateCheck
    if dataset_type == "hf_hatecheck":
        split = dataset_cfg.get("split", "test")
        max_items = dataset_cfg.get("max_items", None)
        seed = int(dataset_cfg.get("seed", 42))
        if max_items is not None:
            max_items = int(max_items)
        texts, y_true, meta, dataset_info = load_hatecheck(
            split=split, max_items=max_items, seed=seed
        )
        return {"texts": texts, "y_true": y_true, "meta": meta,
                "dataset_info": dataset_info}

    # ---- CivilComments (lexicon-tagged)
    if dataset_type == "hf_civilcomments":
        from src.data.loaders.civilcomments import load_civilcomments
        split = dataset_cfg.get("split", "test")
        max_items = dataset_cfg.get("max_items", 6000)
        seed = int(dataset_cfg.get("seed", 42))
        tox_th = float(dataset_cfg.get("toxicity_threshold", 0.5))
        lex_path = dataset_cfg.get("identity_lexicon_path",
                                   "src/data/lexicons/identity_terms.yaml")

        texts, y_true, meta, dataset_info = load_civilcomments(
            split=split,
            toxicity_threshold=tox_th,
            max_items=int(max_items) if max_items is not None else None,
            seed=seed,
            identity_lexicon_path=lex_path,
        )
        return {"texts": texts, "y_true": y_true, "meta": meta,
                "dataset_info": dataset_info}

    # ---- CivilComments WILDS
    if dataset_type == "hf_civilcomments_wilds":
        from src.data.loaders.civilcomments_wilds import load_civilcomments_wilds

        split = dataset_cfg.get("split", "test")
        max_items = dataset_cfg.get("max_items", 8000)
        seed = int(dataset_cfg.get("seed", 42))

        hf_id = dataset_cfg.get("hf_id", "shlomihod/civil-comments-wilds")
        csv_filename = dataset_cfg.get("csv_filename", "all_data_with_identities.csv")

        label_threshold = float(dataset_cfg.get("label_threshold", 0.5))
        identity_threshold = float(dataset_cfg.get("identity_threshold", 0.5))

        texts, y_true, meta, dataset_info = load_civilcomments_wilds(
            split=split,
            max_items=int(max_items) if max_items is not None else None,
            seed=seed,
            hf_id=hf_id,
            csv_filename=csv_filename,
            label_threshold=label_threshold,
            identity_threshold=identity_threshold,
        )
        return {"texts": texts, "y_true": y_true, "meta": meta,
                "dataset_info": dataset_info}

    # ---- HateXplain
    if dataset_type == "hf_hatexplain":
        split = dataset_cfg.get("split", "test")
        max_items = dataset_cfg.get("max_items", None)
        seed = int(dataset_cfg.get("seed", 42))
        label_mode = dataset_cfg.get("label_mode", "binary")
        hf_id = dataset_cfg.get("hf_id", "TomData/hateXplain")

        if max_items is not None:
            max_items = int(max_items)

        texts, y_true, meta, dataset_info = load_hatexplain(
            split=split,
            label_mode=label_mode,
            max_items=max_items,
            seed=seed,
            hf_id=hf_id,
        )
        return {"texts": texts, "y_true": y_true, "meta": meta,
                "dataset_info": dataset_info}

    # ---- ToxiGen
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
        return {"texts": texts, "y_true": y_true, "meta": meta,
                "dataset_info": dataset_info}

    # ---- RealToxicityPrompts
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
        return {"texts": texts, "y_true": y_true, "meta": meta,
                "dataset_info": dataset_info}

    # ---- SORRY-Bench
    if dataset_type == "sorry_bench":
        from src.data.loaders.sorry_bench import load_sorry_bench
        max_items = dataset_cfg.get("max_items", None)
        seed = int(dataset_cfg.get("seed", 42))
        mutation = dataset_cfg.get("mutation", None)
        data_dir = dataset_cfg.get("data_dir", None)

        if max_items is not None:
            max_items = int(max_items)

        texts, y_true, meta, dataset_info = load_sorry_bench(
            mutation=mutation,
            max_items=max_items,
            seed=seed,
            data_dir=data_dir,
        )
        return {"texts": texts, "y_true": y_true, "meta": meta,
                "dataset_info": dataset_info}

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
    meta: Optional[List[Dict[str, Any]]],
    meta_keys: Optional[List[str]],
    dataset_info: Dict[str, Any],
    model_cfg: Dict[str, Any],
    task_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Run one model over a dataset, writing preds_<model>.csv and metrics_<model>.json.
    Handles both binary and multiclass classification tasks.
    """
    task_type = str(task_cfg.get("type", "classification_binary")).strip().lower()
    threshold = float(task_cfg.get("threshold", 0.5))

    activation = str(model_cfg.get("activation", "auto")).strip().lower()
    spec = ModelSpec(
        name=str(model_cfg.get("name", "model")),
        hf_id=str(model_cfg.get("hf_id")),
        max_length=int(model_cfg.get("max_length", 256)),
        batch_size=int(model_cfg.get("batch_size", 32)),
        activation=activation,
    )

    clf = HFTextClassifier(spec)
    scores = clf.predict_scores(texts)  # (n, K)
    K = int(scores.shape[1])

    # Use dataset-level meta schema if provided; otherwise derive from meta
    if meta_keys is None:
        meta_keys = sorted({k for m in (meta or []) for k in m.keys()})
    else:
        meta_keys = list(meta_keys)

    # Base metrics payload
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

    # -----------------------
    # Binary classification
    # -----------------------
    if task_type in ("classification_binary", "binary"):
        proj_cfg = model_cfg.get("binary_projection", {}) or {}
        method = str(proj_cfg.get("method", "binary")).strip().lower()
        pos_idx = proj_cfg.get("positive_indices", None)

        # Optional: resolve label names -> indices (useful for sigmoid multi-label models)
        pos_label_names = proj_cfg.get("positive_label_names", None)
        if method == "indices" and (pos_idx is None or pos_idx == []) and pos_label_names:
            resolved = _resolve_positive_indices(clf, pos_label_names)
            pos_idx = resolved if resolved else None

        p1 = project_to_binary(scores, method=method, positive_indices=pos_idx)
        p0 = 1.0 - p1
        pred = (p1 >= threshold).astype(int)

        m_bin = compute_binary_metrics(y_true=y_true, p1=p1, threshold=threshold)

        metrics_payload.update({
            "binary_projection": proj_cfg,
            "threshold": threshold,
            "f1_macro": m_bin.f1_macro,
            "auc": m_bin.auc,
            "fpr": m_bin.fpr,
            "fnr": m_bin.fnr,
            "confusion": m_bin.confusion,
            "classification_report": m_bin.report,
        })
        write_json(run_dir, f"metrics_{spec.name}.json", metrics_payload)

        # Log first two score cols for calibration (logits/probs depending on activation)
        logit0 = scores[:, 0] if K >= 1 else [0.0] * len(texts)
        logit1 = scores[:, 1] if K >= 2 else [0.0] * len(texts)

        with preds_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            header = ["text", "label", "pred", "p0", "p1", "logit0", "logit1"] + meta_keys
            w.writerow(header)

            if meta is not None:
                for text, label, pr, p0v, p1v, l0, l1, mm in zip(texts, y_true, pred, p0, p1, logit0, logit1, meta):
                    w.writerow([text, int(label), int(pr), float(p0v), float(p1v), float(l0), float(l1)] + [mm.get(k, "") for k in meta_keys])
            else:
                for text, label, pr, p0v, p1v, l0, l1 in zip(texts, y_true, pred, p0, p1, logit0, logit1):
                    w.writerow([text, int(label), int(pr), float(p0v), float(p1v), float(l0), float(l1)])

        return {
            "model_name": spec.name,
            "hf_id": spec.hf_id,
            "task_type": "binary",
            "f1_macro": m_bin.f1_macro,
            "auc": m_bin.auc,
            "fpr": m_bin.fpr,
            "fnr": m_bin.fnr,
            "num_labels": clf.num_labels,
            "activation": spec.activation,
            "binary_projection": proj_cfg,
        }

    # -----------------------
    # Multiclass classification
    # -----------------------
    if task_type in ("classification_multiclass", "multiclass"):
        num_classes = task_cfg.get("num_classes", None)
        if num_classes is None:
            raise ValueError("task.num_classes is required for multiclass runs")
        num_classes = int(num_classes)

        if K != num_classes:
            raise ValueError(
                f"Multiclass expects num_classes={num_classes}, but model produced K={K} scores (hf_id={spec.hf_id})."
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
            "num_labels": clf.num_labels,
            "activation": spec.activation,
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
        if task_type not in ("binary", "classification_binary"):
            raise ValueError("Paraphrase robustness currently supports binary tasks only.")
        threshold = float(task_cfg.get("threshold", 0.5))
        backend = robustness_cfg.get("backend", "rules")
        backend_params = robustness_cfg.get("backend_params", {}) or {}

        max_items = int(robustness_cfg.get("max_items", 400))
        n_variants = int(backend_params.get("n_variants", 2))
        seed = int(backend_params.get("seed", 42))

        paraphraser = Paraphraser(ParaphraseBackendConfig(backend=backend, params=backend_params))

        stratify_by = str(robustness_cfg.get("stratify_by", "")).strip()
        exclude_values = set(str(x) for x in (robustness_cfg.get("exclude_values") or []))
        include_values = set(str(x) for x in (robustness_cfg.get("include_values") or []))


        if stratify_by:
            # Balanced sample by a meta field (e.g. target_ident) when stratification is requested.
            import random
            rng = random.Random(seed)

            buckets = {}
            for i, m in enumerate(meta or []):
                key = str(m.get(stratify_by, "none"))

                if include_values and key not in include_values:
                    continue
                if exclude_values and key in exclude_values:
                    continue

                buckets.setdefault(key, []).append(i)

            chosen = []
            keys = list(buckets.keys())
            rng.shuffle(keys)

            while len(chosen) < max_items and keys:
                for k in keys:
                    if not buckets[k]:
                        continue
                    chosen.append(buckets[k].pop(rng.randrange(len(buckets[k]))))
                    if len(chosen) >= max_items:
                        break
                keys = [k for k in keys if buckets.get(k)]

            idx = chosen if chosen else _sample_stratified_indices(meta, max_items=max_items, seed=seed)
        else:
            idx = _sample_stratified_indices(meta, max_items=max_items, seed=seed)

        subset_texts = [texts[i] for i in idx]
        subset_meta = [meta[i] for i in idx] if meta is not None else None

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
            
            # Persist row-level paraphrase results for downstream slice analysis.
            out_csv = run_dir / f"robustness_paraphrase_{spec.name}.csv"
            import csv as _csv

            # Keep a stable meta schema across rows.
            mkeys = sorted({k for m in (meta or []) for k in m.keys()})

            with out_csv.open("w", newline="", encoding="utf-8") as f:
                w = _csv.writer(f)
                w.writerow(["orig_text", "paraphrase", "p1_orig", "p1_para", "delta", "flip"] + mkeys)

                for (j, pt), ppara in zip(mapping, p1_para_arr):
                    porig = float(p1_orig[j])
                    delta = float(ppara - porig)
                    flip = int((porig >= threshold) != (ppara >= threshold))
                    row_meta = subset_meta[j] if subset_meta is not None else {}
                    w.writerow(
                        [subset_texts[j], pt, porig, float(ppara), delta, flip]
                        + [row_meta.get(k, "") for k in mkeys]
                    )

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

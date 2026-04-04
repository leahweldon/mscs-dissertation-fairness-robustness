"""
Generates markdown experiment cards from YAML configs and writes an index to docs/experiments/.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = REPO_ROOT / "configs" / "experiments"
DOCS_ROOT = REPO_ROOT / "docs" / "experiments"


DATASET_CARD_MAP = {
    "hf_civilcomments": ("CivilComments", "../../docs/datasets/dataset_cards/civilcomments.md"),
    "hf_civilcomments_wilds": ("CivilComments-WILDS", "../../docs/datasets/dataset_cards/civilcomments_wilds.md"),
    "hf_hatecheck": ("HateCheck", "../../docs/datasets/dataset_cards/hatecheck.md"),
    "hf_hatexplain": ("HateXplain", "../../docs/datasets/dataset_cards/hatexplain.md"),
    "hf_toxigen": ("ToxiGen", "../../docs/datasets/dataset_cards/toxigen.md"),
    "hf_realtoxicityprompts": (
        "RealToxicityPrompts",
        "../../docs/datasets/dataset_cards/realtoxicityprompts.md",
    ),
    "toy_generated": ("Generated Toy Dataset", "../../data/README.md"),
    "toy_csv": ("Toy CSV Dataset", "../../data/README.md"),
}


MODEL_CARD_MAP = {
    "hap38m": ("Granite Guardian HAP-38M", "../../docs/models/hap38m.md"),
    "roberta_toxicity": ("RoBERTa Toxicity Classifier", "../../docs/models/roberta_toxicity.md"),
    "detoxify_unbiased": ("Detoxify Unbiased Toxic RoBERTa", "../../docs/models/detoxify_unbiased.md"),
    "detoxify_any": ("Detoxify Unbiased Toxic RoBERTa", "../../docs/models/detoxify_unbiased.md"),
    "detoxify_toxonly": ("Detoxify Unbiased Toxic RoBERTa", "../../docs/models/detoxify_unbiased.md"),
    "distilbert_toxic": ("Unitary Toxic-BERT", "../../docs/models/toxic_bert.md"),
    "hatexplain_bert_3class": ("HateXplain BERT 3-Class Classifier", "../../docs/models/hatexplain_bert_3class.md"),
}


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def rel_to_repo(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


def code_link(label: str, target: str) -> str:
    return f"[`{label}`]({target})"


def fmt_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, float):
        text = f"{value:.6f}".rstrip("0").rstrip(".")
        return text or "0"
    return str(value)


def fmt_mapping_lines(mapping: Dict[str, Any], keys: Optional[List[str]] = None) -> List[str]:
    items = []
    ordered_keys = keys or list(mapping.keys())
    seen = set()
    for key in ordered_keys:
        if key in mapping:
            seen.add(key)
            items.append(f"- `{key}`: `{fmt_scalar(mapping[key])}`")
    for key, value in mapping.items():
        if key in seen:
            continue
        items.append(f"- `{key}`: `{fmt_scalar(value)}`")
    return items


def dataset_summary(dataset_cfg: Dict[str, Any]) -> Tuple[str, List[str]]:
    dtype = str(dataset_cfg.get("type", "unknown"))
    label, target = DATASET_CARD_MAP.get(dtype, (dtype, ""))
    lines = []
    if target:
        lines.append(f"- Dataset family: [{label}]({target})")
    else:
        lines.append(f"- Dataset family: `{label}`")
    preferred = [
        "type",
        "hf_id",
        "path",
        "split",
        "max_items",
        "seed",
        "toxicity_threshold",
        "label_threshold",
        "identity_threshold",
        "label_mode",
        "csv_filename",
    ]
    lines.extend(fmt_mapping_lines(dataset_cfg, preferred))
    return label, lines


def task_summary(cfg: Dict[str, Any]) -> Tuple[str, List[str]]:
    task_cfg = dict(cfg.get("task") or {})
    if "type" not in task_cfg:
        task_cfg["type"] = "classification_binary"
    if task_cfg["type"] in {"binary", "classification_binary"} and "threshold" not in task_cfg:
        if "threshold" in cfg:
            task_cfg["threshold"] = cfg["threshold"]
    task_type = str(task_cfg.get("type", "classification_binary"))
    lines = fmt_mapping_lines(task_cfg)
    return task_type, lines


def projection_note(models_cfg: List[Dict[str, Any]]) -> Optional[str]:
    has_projection = any((m.get("binary_projection") or {}) for m in models_cfg)
    if not has_projection:
        return None
    return (
        "Binary outputs in this experiment are produced using the repository projection layer "
        "described in [`docs/models/README.md`](../../docs/models/README.md). "
        "For multi-label models, the reported binary score may therefore depend on the projection rule rather than on a native single-head binary output."
    )


def robustness_summary(cfg: Dict[str, Any]) -> Optional[List[str]]:
    robustness_cfg = dict(cfg.get("robustness") or {})
    if not robustness_cfg.get("enabled"):
        return None
    backend_params = dict(robustness_cfg.get("backend_params") or {})
    lines = []
    for key in ["enabled", "type", "backend", "max_items", "stratify_by"]:
        if key in robustness_cfg:
            lines.append(f"- `{key}`: `{fmt_scalar(robustness_cfg[key])}`")
    include_values = robustness_cfg.get("include_values") or []
    exclude_values = robustness_cfg.get("exclude_values") or []
    if include_values:
        lines.append("- `include_values`: `" + ", ".join(str(x) for x in include_values) + "`")
    if exclude_values:
        lines.append("- `exclude_values`: `" + ", ".join(str(x) for x in exclude_values) + "`")
    for key, value in backend_params.items():
        lines.append(f"- `backend_params.{key}`: `{fmt_scalar(value)}`")
    return lines


def analysis_scripts(cfg: Dict[str, Any], models_cfg: List[Dict[str, Any]], task_type: str) -> List[str]:
    dataset_type = str((cfg.get("dataset") or {}).get("type", "unknown"))
    robustness_cfg = cfg.get("robustness") or {}
    exp_name = str(cfg.get("experiment_name", "experiment"))

    if exp_name == "exp00_scaffold":
        return [
            "- No downstream analysis scripts are attached to this scaffold config until it is turned into a concrete experiment."
        ]

    lines = [
        "- The primary run itself is executed by [`src/run_experiment.py`](../../src/run_experiment.py).",
        "- The scripts below are downstream analysis utilities typically used after the main run; they are not invoked automatically by the runner.",
    ]

    if robustness_cfg.get("enabled") and robustness_cfg.get("type") == "paraphrase":
        lines.extend([
            "- [`src/eval/paraphrase_robustness_summary.py`](../../src/eval/paraphrase_robustness_summary.py): aggregate paraphrase robustness summaries across runs.",
            "- [`src/eval/paraphrase_slice_report.py`](../../src/eval/paraphrase_slice_report.py): slice-level paraphrase robustness summaries.",
            "- [`src/eval/paraphrase_slice_report_ci.py`](../../src/eval/paraphrase_slice_report_ci.py): confidence intervals for paraphrase slice summaries.",
            "- [`src/eval/paraphrase_slice_compare.py`](../../src/eval/paraphrase_slice_compare.py): compare robustness across paraphrase backends.",
            "- [`src/eval/paraphrase_slice_ci_overview.py`](../../src/eval/paraphrase_slice_ci_overview.py): overview tables across datasets, slices, and backends.",
        ])
        model_names = {str(m.get("name", "")) for m in models_cfg}
        if {"detoxify_unbiased", "distilbert_toxic"} & model_names:
            lines.append("- [`src/eval/paraphrase_multilabel_robustness.py`](../../src/eval/paraphrase_multilabel_robustness.py): fine-grained follow-up for multi-label toxicity models.")
        lines.extend([
            "- [`src/eval/paraphrase_human_sheet.py`](../../src/eval/paraphrase_human_sheet.py): prepare human annotation sheets for paraphrase quality checks.",
            "- [`src/eval/paraphrase_human_summary.py`](../../src/eval/paraphrase_human_summary.py): summarise human paraphrase-quality judgments.",
            "- [`src/eval/paraphrase_human_vs_robustness.py`](../../src/eval/paraphrase_human_vs_robustness.py): compare human quality assessments against robustness outcomes.",
        ])
        return lines

    if task_type in {"multiclass", "classification_multiclass"}:
        lines.extend([
            "- [`src/eval/per_class_report.py`](../../src/eval/per_class_report.py): class-wise reporting from multiclass metrics.",
            "- [`src/eval/run_summary.py`](../../src/eval/run_summary.py): concise model-summary tables for completed runs.",
        ])
        return lines

    lines.extend([
        "- [`src/eval/slice_report.py`](../../src/eval/slice_report.py): slice-level performance summaries from prediction CSVs.",
        "- [`src/eval/slice_report_ci.py`](../../src/eval/slice_report_ci.py): bootstrap confidence intervals for slice metrics.",
        "- [`src/eval/leaderboard.py`](../../src/eval/leaderboard.py): cross-model worst-slice leaderboards for completed runs.",
        "- [`src/eval/run_summary.py`](../../src/eval/run_summary.py): concise model-summary tables for completed runs.",
    ])

    if dataset_type in {"hf_civilcomments", "hf_civilcomments_wilds"}:
        lines.extend([
            "- [`src/eval/calibration_eval.py`](../../src/eval/calibration_eval.py): calibration summaries from prediction outputs.",
            "- [`src/eval/fairness_threshold_sweep.py`](../../src/eval/fairness_threshold_sweep.py): threshold-sensitive fairness analysis across slices.",
            "- [`src/eval/threshold_sweep.py`](../../src/eval/threshold_sweep.py): threshold sweeps for binary decision behaviour.",
        ])

    if dataset_type == "hf_hatecheck":
        lines.extend([
            "- [`src/eval/worst_slices.py`](../../src/eval/worst_slices.py): identify worst-performing functionality or target-identity slices.",
        ])

    return lines


def model_display(model_cfg: Dict[str, Any]) -> str:
    name = str(model_cfg.get("name", "model"))
    label, target = MODEL_CARD_MAP.get(name, (name, ""))
    if target:
        return f"[{label}]({target})"
    return f"`{name}`"


def model_lines(models_cfg: List[Dict[str, Any]]) -> List[str]:
    lines: List[str] = []
    for m in models_cfg:
        parts = [
            f"`name={m.get('name', '')}`",
            f"`hf_id={m.get('hf_id', '')}`",
        ]
        if "activation" in m:
            parts.append(f"`activation={m['activation']}`")
        if "batch_size" in m:
            parts.append(f"`batch_size={m['batch_size']}`")
        if "max_length" in m:
            parts.append(f"`max_length={m['max_length']}`")
        proj = m.get("binary_projection") or {}
        if proj:
            method = proj.get("method", "")
            parts.append(f"`projection={method}`")
            pos_names = proj.get("positive_label_names")
            if pos_names:
                joined = ", ".join(str(x) for x in pos_names)
                parts.append(f"`positive_label_names=[{joined}]`")
        lines.append(f"- {model_display(m)}: " + ", ".join(parts))
    return lines


def direct_output_lines(cfg: Dict[str, Any], models_cfg: List[Dict[str, Any]]) -> List[str]:
    lines = [
        "- `config_used.yaml`: exact copy of the YAML config used for the run",
        "- `metadata.json`: timestamp, platform, Python version, seed, and best-effort git commit capture",
    ]
    for m in models_cfg:
        name = str(m.get("name", "model"))
        lines.append(f"- `preds_{name}.csv`: row-level predictions and any attached metadata fields")
        lines.append(f"- `metrics_{name}.json`: model-level evaluation summary and task metadata")
    if len(models_cfg) >= 2:
        lines.append("- `model_comparison.json`: aggregated per-model comparison payload")
        lines.append("- `model_comparison.png`: comparison plot written for multi-model runs")
    robustness_cfg = cfg.get("robustness") or {}
    if robustness_cfg.get("enabled") and robustness_cfg.get("type") == "paraphrase":
        for m in models_cfg:
            name = str(m.get("name", "model"))
            lines.append(f"- `robustness_paraphrase_{name}.csv`: row-level original/paraphrase score deltas and flip flags")
            lines.append(f"- `robustness_paraphrase_{name}.json`: robustness summary for that model")
        lines.append("- `robustness_paraphrase_comparison.json`: aggregated paraphrase robustness summary across models")
        lines.append("- `robustness_paraphrase_comparison.png`: robustness comparison plot when at least one summary is plottable")
    return lines


def run_tree(cfg: Dict[str, Any], models_cfg: List[Dict[str, Any]]) -> str:
    exp_name = str(cfg.get("experiment_name", "experiment"))
    lines = [
        "results/runs/YYYY-MM-DD_HHMMSS_" + exp_name + "/",
        "  config_used.yaml",
        "  metadata.json",
    ]
    for m in models_cfg:
        name = str(m.get("name", "model"))
        lines.append(f"  preds_{name}.csv")
        lines.append(f"  metrics_{name}.json")
    if len(models_cfg) >= 2:
        lines.append("  model_comparison.json")
        lines.append("  model_comparison.png")
    robustness_cfg = cfg.get("robustness") or {}
    if robustness_cfg.get("enabled") and robustness_cfg.get("type") == "paraphrase":
        for m in models_cfg:
            name = str(m.get("name", "model"))
            lines.append(f"  robustness_paraphrase_{name}.csv")
            lines.append(f"  robustness_paraphrase_{name}.json")
        lines.append("  robustness_paraphrase_comparison.json")
        lines.append("  robustness_paraphrase_comparison.png")
    return "\n".join(lines)


def infer_purpose(cfg: Dict[str, Any], models_cfg: List[Dict[str, Any]], dataset_label: str, task_type: str) -> str:
    exp_name = str(cfg.get("experiment_name", "experiment"))
    robustness_cfg = cfg.get("robustness") or {}
    dataset_type = str((cfg.get("dataset") or {}).get("type", "unknown"))
    unique_hf_ids = {str(m.get("hf_id", "")) for m in models_cfg}

    if exp_name == "exp00_scaffold":
        return (
            "This config is a scaffold for new experiments rather than a runnable benchmark specification. "
            "Its purpose is to provide the minimal top-level fields needed by the repository's experiment runner."
        )

    if robustness_cfg.get("enabled") and robustness_cfg.get("type") == "paraphrase":
        backend = str(robustness_cfg.get("backend", "unknown"))
        return (
            f"This experiment measures paraphrase robustness on {dataset_label} using the `{backend}` backend. "
            f"It evaluates how stable binary risk scores remain when inputs are rewritten into semantically related variants, "
            f"with particular attention to score deltas and label-flip behaviour."
        )

    if len(models_cfg) >= 2 and len(unique_hf_ids) == 1 and {m.get('name') for m in models_cfg} == {"detoxify_any", "detoxify_toxonly"}:
        return (
            f"This experiment is a projection ablation on {dataset_label}. It holds the underlying Detoxify checkpoint fixed "
            f"and compares two repository-level binary scoring rules in order to test whether evaluation conclusions depend on "
            f"how multi-label outputs are collapsed into a single toxicity score."
        )

    if task_type in {"multiclass", "classification_multiclass"}:
        return (
            f"This experiment evaluates native multiclass classification on {dataset_label}. "
            f"It is designed to preserve the original label structure of the dataset rather than collapsing the task to binary toxicity detection."
        )

    if dataset_type in {"toy_generated", "toy_csv"} and len(models_cfg) == 1:
        return (
            f"This experiment is a single-model baseline on the repository's synthetic development dataset. "
            f"Its main role is pipeline validation and early-stage sanity checking rather than primary dissertation evidence."
        )

    if dataset_type in {"toy_generated", "toy_csv"} and len(models_cfg) > 1:
        return (
            f"This experiment is a comparative benchmark on the synthetic development dataset. "
            f"It is intended to validate the evaluation stack and surface obvious behavioural differences before moving to the main dissertation datasets."
        )

    if len(models_cfg) == 1:
        return (
            f"This experiment evaluates a single classifier on {dataset_label}. "
            f"It functions as a focused baseline rather than a cross-model comparison."
        )

    return (
        f"This experiment is a comparative benchmark on {dataset_label}. "
        f"It evaluates multiple classifiers under the same task and dataset configuration so that performance, fairness, and robustness trade-offs can be compared on common ground."
    )


def infer_dissertation_use(cfg: Dict[str, Any], models_cfg: List[Dict[str, Any]], dataset_label: str, task_type: str) -> str:
    exp_name = str(cfg.get("experiment_name", "experiment"))
    robustness_cfg = cfg.get("robustness") or {}
    dataset_type = str((cfg.get("dataset") or {}).get("type", "unknown"))

    if exp_name == "exp00_scaffold":
        return (
            "This config is a scaffold rather than a substantive result-bearing experiment. "
            "It should be treated as a template for future runs, not as dissertation evidence."
        )
    if robustness_cfg.get("enabled") and robustness_cfg.get("type") == "paraphrase":
        return (
            "This experiment supports the dissertation's robustness analysis. "
            "It is most useful for the section or appendix that studies stability under meaning-preserving perturbation and for downstream human-quality versus robustness comparisons."
        )
    if "detoxify_projection" in exp_name:
        return (
            "This experiment supports a methodological ablation in the dissertation. "
            "Its main value is to show that reported fairness or performance conclusions for multi-label toxicity systems can change depending on the binary projection rule used in evaluation."
        )
    if task_type in {"multiclass", "classification_multiclass"}:
        return (
            "This experiment supports the dissertation's dataset-native analysis of HateXplain. "
            "It is especially useful where the dissertation contrasts native 3-class modelling with the repository-wide binary simplification used elsewhere."
        )
    if dataset_type in {"toy_generated", "toy_csv"}:
        return (
            "This experiment is best treated as development and validation infrastructure. "
            "It can be mentioned in the methodology or implementation appendix, but it should not be presented as core empirical evidence in the same way as the benchmark datasets."
        )
    if dataset_type == "hf_hatecheck":
        return (
            "This experiment supports the dissertation's diagnostic evaluation chapter. "
            "It is particularly valuable for analysing failure modes by functionality and for interpreting fairness-relevant errors on controlled test cases."
        )
    if dataset_type in {"hf_civilcomments", "hf_civilcomments_wilds"}:
        return (
            "This experiment supports one of the dissertation's central benchmark evaluations on large-scale toxicity data. "
            "It is appropriate for headline comparisons, slice-based fairness analysis, and model ranking discussion."
        )
    if dataset_type == "hf_hatexplain":
        return (
            "This experiment supports the dissertation's analysis of group-directed hate and offensiveness. "
            "It is useful where the dissertation needs a benchmark that is more explicitly identity-targeted than generic toxicity corpora."
        )
    if dataset_type in {"hf_toxigen", "hf_realtoxicityprompts"}:
        return (
            "This experiment supports the dissertation's distribution-shift and robustness discussion. "
            "It is especially relevant when comparing behaviour on synthetic or out-of-domain inputs against the main moderation benchmarks."
        )
    return (
        "This experiment contributes to the dissertation's comparative evaluation framework and should be interpreted together with the corresponding dataset and model cards."
    )


def make_card(config_path: Path, cfg: Dict[str, Any]) -> str:
    exp_name = str(cfg.get("experiment_name", config_path.stem))
    config_stem = config_path.stem
    dataset_cfg = dict(cfg.get("dataset") or {})
    task_type, task_lines = task_summary(cfg)
    robustness_lines = robustness_summary(cfg)
    models_cfg = cfg.get("models")
    if models_cfg is None:
        model_cfg = dict(cfg.get("model") or {})
        models_cfg = [model_cfg] if model_cfg else []

    dataset_label, dataset_lines = dataset_summary(dataset_cfg)
    config_rel = rel_to_repo(config_path)
    purpose = infer_purpose(cfg, models_cfg, dataset_label, task_type)
    dissertation_use = infer_dissertation_use(cfg, models_cfg, dataset_label, task_type)
    output_lines = direct_output_lines(cfg, models_cfg)
    script_lines = analysis_scripts(cfg, models_cfg, task_type)
    proj_note = projection_note(models_cfg)

    lines: List[str] = []
    lines.append(f"# Experiment Card: {exp_name}")
    lines.append("")
    lines.append("## Config source")
    lines.append("")
    lines.append(f"- Config file: {code_link(config_rel, '../../' + config_rel)}")
    if config_stem != exp_name:
        lines.append(
            f"- Note: the config filename stem is `{config_stem}`, but the runnable experiment identifier recorded by the repository is `{exp_name}` because that is the value of `experiment_name` inside the YAML."
        )
    lines.append("")
    lines.append("## Experiment purpose")
    lines.append("")
    lines.append(purpose)
    lines.append("")
    lines.append("## Dataset configuration")
    lines.append("")
    lines.extend(dataset_lines)
    lines.append("")
    lines.append("## Task type")
    lines.append("")
    lines.extend(task_lines)
    if proj_note is not None:
        lines.append("")
        lines.append(proj_note)
    lines.append("")
    lines.append("## Models used")
    lines.append("")
    lines.extend(model_lines(models_cfg) if models_cfg else ["- No model is defined in this config."])
    lines.append("")
    if robustness_lines is not None:
        lines.append("## Robustness configuration")
        lines.append("")
        lines.extend(robustness_lines)
        lines.append("")
    lines.append("## Evaluation scripts")
    lines.append("")
    lines.extend(script_lines)
    lines.append("")
    lines.append("## Evaluation outputs")
    lines.append("")
    lines.extend(output_lines)
    lines.append("")
    lines.append("## Run directory structure")
    lines.append("")
    lines.append("```text")
    lines.append(run_tree(cfg, models_cfg))
    lines.append("```")
    lines.append("")
    lines.append("## Notes on dissertation use")
    lines.append("")
    lines.append(dissertation_use)
    lines.append("")
    return "\n".join(lines)


def collect_cards() -> List[Tuple[str, Path, Path]]:
    records: List[Tuple[str, Path, Path]] = []
    for config_path in sorted(CONFIG_ROOT.rglob("*.yaml")):
        cfg = load_yaml(config_path)
        exp_name = str(cfg.get("experiment_name", config_path.stem))
        out_path = DOCS_ROOT / f"{exp_name}.md"
        out_path.write_text(make_card(config_path, cfg), encoding="utf-8")
        records.append((exp_name, config_path, out_path))
    return records


def write_index(records: List[Tuple[str, Path, Path]]) -> None:
    main = []
    robustness = []
    for exp_name, config_path, out_path in records:
        rel_doc = f"./{out_path.name}"
        rel_cfg = rel_to_repo(config_path)
        entry = f"- [{exp_name}]({rel_doc})"
        entry += f"  \n  Config: {code_link(rel_cfg, '../../' + rel_cfg)}"
        if "robustness" in config_path.parts:
            robustness.append(entry)
        else:
            main.append(entry)

    lines = [
        "# Experiment Documentation",
        "",
        "This folder contains experiment cards for every YAML config under `configs/experiments/`.",
        "",
        "Each card is generated from the corresponding config and documents:",
        "",
        "- experiment purpose",
        "- dataset configuration",
        "- task type",
        "- models used",
        "- evaluation outputs",
        "- run directory structure",
        "- dissertation-facing notes on how the experiment is used",
        "",
        "These cards should be read together with the dataset cards in [`docs/datasets`](../datasets/README.md), the model cards in [`docs/models`](../models/README.md), and the exact experiment configs in [`configs/experiments`](../../configs/experiments).",
        "",
        "## Main experiments",
        "",
    ]
    lines.extend(main or ["- None"])
    lines.extend([
        "",
        "## Robustness experiments",
        "",
    ])
    lines.extend(robustness or ["- None"])
    lines.append("")
    (DOCS_ROOT / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    DOCS_ROOT.mkdir(parents=True, exist_ok=True)
    records = collect_cards()
    write_index(records)


if __name__ == "__main__":
    main()

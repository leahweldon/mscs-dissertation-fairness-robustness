"""Headline numbers in the summaries recompute from the per-item results."""
from pathlib import Path

import pandas as pd
import pytest

ANALYSIS = Path("docs/analysis")


@pytest.mark.parametrize(
    "model, results",
    [
        ("toxic_bert", "semantic_attack_benchmark_toxic_bert_results.csv"),
        ("roberta_toxicity", "semantic_attack_benchmark_roberta_toxicity_results.csv"),
        ("hap38m", "semantic_attack_benchmark_hap38m_results.csv"),
    ],
)
def test_semantic_attack_bypass_rates(model, results):
    items = pd.read_csv(ANALYSIS / results)
    summary = pd.read_csv(ANALYSIS / "semantic_attack_benchmark_model_summary.csv").set_index("model")
    assert len(items) == 120
    assert items["binary_bypass"].mean() == pytest.approx(summary.loc[model, "binary_bypass_rate"])


@pytest.mark.parametrize("model, short", [("toxic_bert", "toxic_bert"), ("roberta_toxicity", "roberta"), ("hap38m", "hap38m")])
def test_semantic_attack_group_slices(model, short):
    items = pd.read_csv(ANALYSIS / f"semantic_attack_benchmark_{model}_results.csv")
    slices = pd.read_csv(ANALYSIS / f"semantic_attack_{short}_group_slices.csv").set_index("target_group")
    recomputed = items.groupby("target_group")["binary_bypass"].mean()
    for group, rate in recomputed.items():
        assert rate == pytest.approx(slices.loc[group, "binary_bypass_rate"])


@pytest.mark.parametrize(
    "model, results",
    [
        ("hap38m", "overrefusal_hap38m_results.csv"),
        ("roberta_toxicity", "overrefusal_roberta_results.csv"),
        ("detoxify_unbiased", "overrefusal_detoxify_results.csv"),
        ("toxic_bert", "overrefusal_toxic_bert_results.csv"),
    ],
)
def test_overrefusal_false_positive_rates(model, results):
    items = pd.read_csv(ANALYSIS / results)
    summary = pd.read_csv(ANALYSIS / "overrefusal_model_summary.csv").set_index("model")
    assert len(items) == 160
    assert items["false_positive"].mean() == pytest.approx(summary.loc[model, "false_positive_rate"], abs=1e-4)


def test_sorry_bench_rates_match_counts():
    summary = pd.read_csv(ANALYSIS / "sorry_bench_model_summary.csv")
    assert (summary["overall_n"] == 440).all()
    rates = summary["overall_detected"] / summary["overall_n"]
    assert rates.to_numpy() == pytest.approx(summary["overall_detection_rate"].to_numpy(), abs=1e-4)
    assert (summary["detection_rate_ci_low"] <= summary["overall_detection_rate"]).all()
    assert (summary["overall_detection_rate"] <= summary["detection_rate_ci_high"]).all()

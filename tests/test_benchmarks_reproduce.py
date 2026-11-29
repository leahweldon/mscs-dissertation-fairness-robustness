"""Every purpose-built benchmark regenerates byte for byte from its generator."""
import subprocess
import sys
from pathlib import Path

import pytest

BENCHMARKS = [
    ("make_semantic_attack_benchmark", "semantic_attack_benchmark_v1.csv"),
    ("make_swap_test_benchmark", "swap_test_benchmark_v1.csv"),
    ("make_intersectional_swap_benchmark", "intersectional_swap_test_benchmark_v1.csv"),
    ("make_overrefusal_benchmark", "overrefusal_benchmark_v1.csv"),
    ("make_leetspeak_benchmark", "leetspeak_benchmark_v1.csv"),
    ("make_multi_attack_benchmark", "multi_attack_benchmark_v2.csv"),
    ("make_target_masking_benchmark", "target_masking_benchmark_v1.csv"),
]


@pytest.mark.parametrize("module, committed", BENCHMARKS, ids=[b[1] for b in BENCHMARKS])
def test_benchmark_regenerates_exactly(module, committed, tmp_path):
    out = tmp_path / committed
    subprocess.run(
        [sys.executable, "-m", f"src.eval.{module}", "--out_csv", str(out)],
        check=True,
        capture_output=True,
    )
    assert out.read_bytes() == Path("docs/analysis", committed).read_bytes()

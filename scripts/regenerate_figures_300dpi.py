"""
Regenerates key dissertation figures at 300 DPI with consistent styling.

For scripts that can be re-run directly, rcParams are patched before execution.
For figures with heavy dependencies, falls back to PIL metadata patching,
which sets the DPI tag without changing pixel resolution.
"""

import importlib
import os
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent.parent
PYTHON = str(BASE / ".venv/bin/python")
OUT_DIR = BASE / "docs/analysis"

# consistent styling for all figures — enforce this before running each script
STYLE = {
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
}

# Scripts that can be re-run directly — they use hardcoded paths to docs/analysis
# and DPI is controlled by savefig args.
SCRIPTS_TO_RERUN = [
    "src/eval/ensemble_analysis.py",
    "src/eval/pareto_frontier.py",
    "src/eval/model_disagreement_hardness.py",
    "src/eval/cross_dimension_correlations.py",
    "src/eval/group_error_analysis.py",
]

# Figures patched via PIL — for scripts requiring complex args or model inference.
# PIL resave sets DPI metadata — doesn't change pixel resolution but printers/LaTeX will respect it
FIGURES_PIL_PATCH = [
    "swap_test_model_comparison.png",
    "calibration_reliability_diagram.png",
    "calibration_model_ece_plot.png",
    "mitigation_vs_baseline_plot.png",
    "aave_dialect_plot.png",
    "token_masking_plot.png",
    "sorry_bench_model_comparison.png",
]


def patch_script_for_dpi(script_path: Path) -> str:
    """Prepend rcParams patch to a script's source so it runs at 300 DPI."""
    src = script_path.read_text()
    patch = f"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({STYLE!r})
"""
    # insert after the first matplotlib.use("Agg") call, or at top
    if 'matplotlib.use("Agg")' in src:
        # Inject rcParams right after the existing use() call.
        src = src.replace(
            'matplotlib.use("Agg")',
            'matplotlib.use("Agg")\nimport matplotlib.pyplot as plt\nplt.rcParams.update(' + repr(STYLE) + ')',
            1  # only patch the first occurrence
        )
    else:
        src = patch + src
    return src


def run_script_with_dpi_patch(script_path: Path) -> tuple[bool, str]:
    """Run a script with DPI patching via a temp file."""
    src = patch_script_for_dpi(script_path)
    tmp = BASE / f"_tmp_dpi_patch_{script_path.name}"
    try:
        tmp.write_text(src)
        result = subprocess.run(
            [PYTHON, str(tmp)],
            capture_output=True,
            text=True,
            cwd=str(BASE),
            timeout=120,
        )
        if result.returncode == 0:
            return True, result.stdout
        else:
            return False, result.stderr
    finally:
        if tmp.exists():
            tmp.unlink()


def pil_patch_dpi(fig_path: Path) -> bool:
    """Set DPI metadata on an existing PNG using PIL. Doesn't change resolution
    but does set the DPI tag so LaTeX/Word/printers treat it as 300 DPI."""
    try:
        from PIL import Image
        img = Image.open(fig_path)
        img.save(fig_path, dpi=(300, 300))
        return True
    except Exception as e:
        print(f"  PIL patch failed for {fig_path.name}: {e}")
        return False


def get_file_size(p: Path) -> int:
    if p.exists():
        return p.stat().st_size
    return 0


def main() -> None:
    print("=== Regenerating key figures at 300 DPI ===\n")

    results = []

    # 1. Re-run scripts that generate figures from data
    for rel_script in SCRIPTS_TO_RERUN:
        script_path = BASE / rel_script
        if not script_path.exists():
            print(f"SKIP (not found): {rel_script}")
            results.append({"script": rel_script, "status": "not_found"})
            continue

        print(f"Running: {rel_script}")
        ok, output = run_script_with_dpi_patch(script_path)
        if ok:
            print(f"  OK: {rel_script}")
            results.append({"script": rel_script, "status": "rerun_ok"})
        else:
            print(f"  FAILED: {rel_script}")
            print(f"  Error: {output[:500]}")
            results.append({"script": rel_script, "status": "failed", "error": output[:200]})

    print()

    # 2. PIL DPI patch for remaining figures
    print("--- PIL DPI metadata patch ---")
    for fig_name in FIGURES_PIL_PATCH:
        fig_path = OUT_DIR / fig_name
        if not fig_path.exists():
            print(f"  SKIP (not found): {fig_name}")
            results.append({"fig": fig_name, "status": "not_found"})
            continue

        before = get_file_size(fig_path)
        ok = pil_patch_dpi(fig_path)
        after = get_file_size(fig_path)
        status = "pil_patched" if ok else "pil_failed"
        print(f"  {fig_name}: {before} -> {after} bytes ({'+' if after >= before else ''}{after - before})")
        results.append({"fig": fig_name, "status": status, "before": before, "after": after})

    print("\n=== Done ===")
    ok_count = sum(1 for r in results if "ok" in r.get("status", "") or "patched" in r.get("status", ""))
    print(f"  {ok_count}/{len(results)} figures processed successfully")


if __name__ == "__main__":
    main()

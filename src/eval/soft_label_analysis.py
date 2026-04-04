"""
Soft-label analysis using HateXplain annotator distributions.

Rather than treating the majority label as ground truth, the fraction of annotators
who labelled a text as toxic is used as a soft label. This asks whether models are
calibrated to human uncertainty, not just binary accuracy.

See: Peterson et al. (2019), Davani et al. (2022), Plank (2022).
"""
from __future__ import annotations

import argparse
import json
import ssl
import urllib.request
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

_BASE = Path(__file__).resolve().parents[2]
_DEFAULT_OUT = str(_BASE / "docs" / "analysis")
_DEFAULT_RUNS = str(_BASE / "results" / "runs")


def load_hatexplain_raw() -> dict:
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    url = "https://raw.githubusercontent.com/punyajoy/HateXplain/master/Data/dataset.json"
    with urllib.request.urlopen(url, context=ctx, timeout=60) as r:
        return json.load(r)


def compute_soft_label(annotators: list) -> float:
    """Fraction of annotators calling it toxic (hatespeech or offensive)."""
    return sum(1 for a in annotators if a["label"] != "normal") / len(annotators)


def build_soft_label_df(dataset: dict) -> pd.DataFrame:
    records = []
    for post_id, info in dataset.items():
        if len(info["annotators"]) < 2:
            continue
        text = " ".join(info["post_tokens"])
        soft_label = compute_soft_label(info["annotators"])
        binary = [0 if a["label"] == "normal" else 1 for a in info["annotators"]]
        majority = round(sum(binary) / len(binary))
        agree_count = sum(1 for b in binary if b == majority)
        records.append({
            "text_id": post_id,
            "text": text,
            "soft_label": soft_label,
            "agreement_score": agree_count / len(binary),
            "majority_label": majority,
        })
    return pd.DataFrame(records)


def find_hatexplain_run(runs_dir: Path) -> Path:
    candidates = sorted(runs_dir.glob("*exp11_hatexplain*"))
    if not candidates:
        raise FileNotFoundError("No exp11 hatexplain run found")
    return candidates[-1]


def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    return " ".join(text.lower().split())


def _bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    boots = [values[rng.integers(0, n, size=n)].mean() for _ in range(n_boot)]
    return float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=_DEFAULT_OUT)
    ap.add_argument("--runs_dir", default=_DEFAULT_RUNS)
    ap.add_argument("--n_boot", type=int, default=2000)
    args = ap.parse_args()

    out = Path(args.out_dir)
    runs = Path(args.runs_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("=== Soft-Label Analysis ===\n")

    print("Loading HateXplain annotator data...")
    try:
        dataset = load_hatexplain_raw()
        soft_df = build_soft_label_df(dataset)
        print(f"  Built soft-label dataframe: {len(soft_df)} posts")
    except Exception as e:
        print(f"Failed to load HateXplain: {e}")
        return

    run_dir = find_hatexplain_run(runs)
    print(f"\nUsing run: {run_dir}")

    models = ["hap38m", "roberta_toxicity"]
    preds = {}
    for m in models:
        fpath = run_dir / f"preds_{m}.csv"
        if fpath.exists():
            preds[m] = pd.read_csv(fpath)
            print(f"  Loaded {len(preds[m])} preds for {m}")

    if not preds:
        print("No predictions found")
        return

    soft_df["text_norm"] = soft_df["text"].apply(normalize_text)
    merged = soft_df.copy()
    for m, df in preds.items():
        df = df.copy()
        df["text_norm"] = df["text"].apply(normalize_text)
        merged = merged.merge(
            df[["text_norm", "p1", "pred"]].rename(columns={"p1": f"{m}_p1", "pred": f"{m}_pred"}),
            on="text_norm", how="inner",
        )

    print(f"\nMerged: {len(merged)} examples")

    if len(merged) == 0:
        print("Text join failed, using positional match")
        min_len = min(len(soft_df), min(len(df) for df in preds.values()))
        merged = soft_df.head(min_len).copy()
        for m, df in preds.items():
            merged[f"{m}_p1"] = df["p1"].values[:min_len]
            merged[f"{m}_pred"] = df["pred"].values[:min_len]

    per_ex_cols = ["text_id", "soft_label", "agreement_score"]
    for m in models:
        if f"{m}_p1" in merged.columns:
            merged[f"{m}_soft_brier"] = (merged[f"{m}_p1"] - merged["soft_label"]) ** 2
            per_ex_cols += [f"{m}_p1", f"{m}_soft_brier"]
    merged[per_ex_cols].to_csv(out / "soft_label_analysis.csv", index=False)

    summary_rows = []
    print("\nModel calibration to soft labels:")
    for i, m in enumerate(models):
        if f"{m}_p1" not in merged.columns:
            continue
        soft_labels = merged["soft_label"].values
        hard_labels = merged["majority_label"].values
        p1 = merged[f"{m}_p1"].values

        rho, pval = stats.spearmanr(soft_labels, p1)
        print(f"  {m}: Spearman(soft_label, p1) = {rho:.3f} (p={pval:.4f})")

        # Brier scores with bootstrap CIs
        soft_brier_per = (p1 - soft_labels) ** 2
        hard_brier_per = (p1 - hard_labels) ** 2
        sb = float(soft_brier_per.mean())
        hb = float(hard_brier_per.mean())
        sb_lo, sb_hi = _bootstrap_ci(soft_brier_per, n_boot=args.n_boot, seed=i * 2)
        hb_lo, hb_hi = _bootstrap_ci(hard_brier_per, n_boot=args.n_boot, seed=i * 2 + 1)
        print(f"  {m}: soft Brier={sb:.4f} [{sb_lo:.4f},{sb_hi:.4f}], hard Brier={hb:.4f} [{hb_lo:.4f},{hb_hi:.4f}]")

        confident_errors = int((
            ((p1 > 0.8) & (soft_labels < 0.33)) | ((p1 < 0.2) & (soft_labels > 0.67))
        ).sum())
        print(f"  {m}: confident errors = {confident_errors}")

        summary_rows.append({
            "model": m,
            "spearman_rho": round(rho, 4),
            "spearman_p": round(pval, 4),
            "soft_brier": round(sb, 4),
            "soft_brier_ci_low": round(sb_lo, 4),
            "soft_brier_ci_high": round(sb_hi, 4),
            "hard_brier": round(hb, 4),
            "hard_brier_ci_low": round(hb_lo, 4),
            "hard_brier_ci_high": round(hb_hi, 4),
            "brier_improvement": round(hb - sb, 4),
            "n_confident_errors": confident_errors,
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out / "soft_label_summary.csv", index=False)
    print(f"\nSaved summary")

    # scatter: model p1 vs soft label, coloured by agreement
    if not merged.empty:
        model_list = [m for m in models if f"{m}_p1" in merged.columns]
        fig, axes = plt.subplots(1, len(model_list), figsize=(6 * len(model_list), 5))
        if len(model_list) == 1:
            axes = [axes]
        agree_colours = {1.0: "#2ca02c", 0.67: "#ff7f0e", 0.5: "#d62728", 0.33: "#9467bd"}
        agree_labels = {1.0: "Full (3/3)", 0.67: "Majority (2/3)", 0.5: "Mixed", 0.33: "Minority (1/3)"}

        for ax, m in zip(axes, model_list):
            for agree_val, colour in agree_colours.items():
                mask = np.abs(merged["agreement_score"] - agree_val) < 0.05
                if mask.sum() == 0:
                    continue
                ax.scatter(merged[mask]["soft_label"], merged[mask][f"{m}_p1"],
                           alpha=0.3, s=15, color=colour, label=agree_labels.get(agree_val, str(agree_val)))
            ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Perfect calibration")
            rho_row = summary_df[summary_df["model"] == m]
            if len(rho_row) > 0:
                rho_val = rho_row["spearman_rho"].values[0]
                ax.text(0.05, 0.92, f"ρ = {rho_val:.3f}", transform=ax.transAxes, fontsize=10,
                        bbox=dict(boxstyle="round", fc="white", alpha=0.8))
            ax.set_xlabel("Soft label (fraction annotators → toxic)", fontsize=10)
            ax.set_ylabel("Model p(toxic)" if m == model_list[0] else "")
            ax.set_title(m, fontsize=11)
            ax.legend(title="Agreement", fontsize=8, loc="lower right")

        fig.suptitle("Model probability vs soft labels (HateXplain)", fontsize=11)
        plt.tight_layout()
        plt.savefig(out / "soft_label_scatter.png", dpi=150)
        plt.close()
        print("Saved scatter plot")

    # findings markdown
    lines = [
        "# Soft-Label Analysis Findings\n",
        "## Method",
        "HateXplain soft labels: fraction of annotators labelling as toxic.",
        f"Soft Brier = MSE against soft labels; hard Brier = MSE against majority binary.",
        f"Bootstrap CIs: {args.n_boot} resamples.\n",
        "## Results\n",
        "| Model | ρ(soft, p1) | p | Soft Brier (95% CI) | Hard Brier (95% CI) | Δ Brier | Confident Errors |",
        "|-------|------------|---|---------------------|---------------------|---------|-----------------|",
    ]
    for _, row in summary_df.iterrows():
        lines.append(
            f"| {row['model']} | {row['spearman_rho']:.3f} | {row['spearman_p']:.4f} | "
            f"{row['soft_brier']:.4f} [{row['soft_brier_ci_low']:.4f},{row['soft_brier_ci_high']:.4f}] | "
            f"{row['hard_brier']:.4f} [{row['hard_brier_ci_low']:.4f},{row['hard_brier_ci_high']:.4f}] | "
            f"{row['brier_improvement']:+.4f} | {row['n_confident_errors']} |"
        )

    lines += [
        "",
        "## Key Findings",
        "Positive Spearman ρ means models are more confident where humans agree — expected.",
        "If soft Brier > hard Brier: models are overconfident relative to human uncertainty.",
        "If soft Brier < hard Brier: models track annotation distributions better than majority vote suggests.",
        "Confident errors (model p1>0.8 or <0.2 but humans mostly disagree) reveal where model",
        "confidence diverges from epistemic uncertainty in the data.",
        "",
        "## Implications",
        "Binary evaluation hides model behaviour on ambiguous content.",
        "Soft Brier provides a more realistic evaluation on genuinely uncertain examples.",
        "See: Davani et al. (2022), Plank (2022).",
    ]

    (out / "soft_label_findings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Saved findings")
    print("\n=== Soft-label analysis complete ===")


if __name__ == "__main__":
    main()

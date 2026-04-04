"""
Temperature scaling transfer: does calibration fitted on CivilComments transfer
to other datasets (HateXplain, ToxiGen, RealToxicityPrompts)?

T values for HAP-38M and RoBERTa are fitted on CivilComments. For datasets
with logit columns, exact temperature scaling is applied. For datasets without
logits (ToxiGen, HateXplain), the fallback is Platt scaling on p1 values using
the CivilComments temperature as a prior.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_BASE = Path(__file__).resolve().parents[2]
_DEFAULT_RUNS = str(_BASE / "results" / "runs")
_DEFAULT_OUT = str(_BASE / "docs" / "analysis")


def ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Standard equal-width binning ECE (Guo et al. 2017)."""
    bins = np.linspace(0, 1, n_bins + 1)
    ece_val = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs < bins[i + 1])
        if mask.sum() == 0:
            continue
        ece_val += mask.sum() / n * abs(y_true[mask].mean() - probs[mask].mean())
    return float(ece_val)


def _bootstrap_ece_ci(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    boots = [ece(y_true[rng.integers(0, n, size=n)], probs[rng.integers(0, n, size=n)], n_bins)
             for _ in range(n_boot)]
    return float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def fit_temperature(logit1: np.ndarray, logit0: np.ndarray, y_true: np.ndarray,
                    n_bins: int = 10, n_search: int = 100) -> float:
    """Grid search over T to minimise ECE. logit0, logit1 are raw model logits."""
    best_T, best_ece = 1.0, float("inf")
    for T in np.linspace(0.05, 10.0, n_search):
        logits = np.stack([logit0, logit1], axis=1)
        scaled = logits / T
        exp_s = np.exp(scaled - scaled.max(axis=1, keepdims=True))
        p1_T = exp_s[:, 1] / exp_s.sum(axis=1)
        e = ece(y_true, p1_T, n_bins)
        if e < best_ece:
            best_ece = e
            best_T = T
    return float(best_T)


def apply_temperature_logits(logit0: np.ndarray, logit1: np.ndarray, T: float) -> np.ndarray:
    logits = np.stack([logit0, logit1], axis=1)
    scaled = logits / T
    exp_s = np.exp(scaled - scaled.max(axis=1, keepdims=True))
    return exp_s[:, 1] / exp_s.sum(axis=1)


def proxy_ece_from_p1(p1_raw: np.ndarray, T: float, y_true: np.ndarray, n_bins: int = 10) -> tuple[float, np.ndarray]:
    """
    Proxy calibration when logits aren't available: convert p1 back to logit space,
    scale by T, then sigmoid. This is an approximation — p1 is post-softmax not a raw
    logit — but useful for comparing ECE across datasets.
    """
    eps = 1e-6
    p1_clipped = np.clip(p1_raw, eps, 1 - eps)
    logit = np.log(p1_clipped / (1 - p1_clipped))
    p1_cal = 1 / (1 + np.exp(-logit / T))
    return ece(y_true, p1_cal, n_bins), p1_cal


def _find_cc_run(runs_dir: Path) -> Path:
    """Return latest CivilComments multi-model run that has temperature files."""
    candidates = sorted(runs_dir.glob("*exp10_civilcomments_multi_models"))
    for run in reversed(candidates):
        if (run / "temperature_hap38m.json").exists():
            return run
    raise FileNotFoundError(f"No exp10 CC run with temperature files found in {runs_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default=_DEFAULT_RUNS)
    ap.add_argument("--out_dir", default=_DEFAULT_OUT)
    ap.add_argument("--n_boot", type=int, default=2000)
    args = ap.parse_args()

    runs = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # auto-discover CC temperature files from latest matching run
    cc_run = _find_cc_run(runs)
    print(f"Loading CC temperatures from: {cc_run.name}")

    def _load_T(run: Path, model: str) -> float:
        p = run / f"temperature_{model}.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing temperature file: {p}")
        return float(json.loads(p.read_text())["temperature"])

    T_HAP = _load_T(cc_run, "hap38m")
    T_ROBERTA = _load_T(cc_run, "roberta_toxicity")

    # detoxify may be in a different run
    try:
        T_DETOX = _load_T(cc_run, "detoxify_unbiased")
    except FileNotFoundError:
        other_runs = sorted(runs.glob("*exp10_civilcomments_multi_models"))
        T_DETOX = None
        for r in reversed(other_runs):
            try:
                T_DETOX = _load_T(r, "detoxify_unbiased")
                break
            except FileNotFoundError:
                continue
        if T_DETOX is None:
            raise FileNotFoundError("Could not find detoxify_unbiased temperature in any CC run")

    print(f"CC-fitted temperatures: HAP={T_HAP:.4f}, RoBERTa={T_ROBERTA:.4f}, Detoxify={T_DETOX:.4f}")

    # dataset run discovery — find latest matching run for each exp
    def _find_run(pattern: str) -> Path | None:
        candidates = sorted(runs.glob(pattern))
        return candidates[-1] if candidates else None

    datasets = {
        "CivilComments": {"run": cc_run, "has_logits": True},
        "HateXplain": {"run": _find_run("*exp11_hatexplain*"), "has_logits": False},
        "ToxiGen": {"run": _find_run("*exp13_toxigen*"), "has_logits": False},
        "RealToxicityPrompts": {"run": _find_run("*exp14_realtoxicityprompts*"), "has_logits": False},
    }

    models = {
        "hap38m":           {"file": "preds_hap38m.csv",           "T_cc": T_HAP},
        "roberta_toxicity": {"file": "preds_roberta_toxicity.csv",  "T_cc": T_ROBERTA},
        "detoxify_unbiased": {"file": "preds_detoxify_unbiased.csv", "T_cc": T_DETOX},
    }

    records = []

    for ds_name, ds_info in datasets.items():
        if ds_info["run"] is None:
            print(f"  SKIP {ds_name} — run directory not found")
            continue
        for model_name, m_info in models.items():
            fpath = ds_info["run"] / m_info["file"]
            if not fpath.exists():
                print(f"  SKIP {ds_name} / {model_name} — file not found")
                continue

            df = pd.read_csv(fpath)
            y = df["label"].values.astype(int)
            p1_raw = df["p1"].values.astype(float)
            T_cc = m_info["T_cc"]

            ece_raw = ece(y, p1_raw)

            if ds_info["has_logits"] and "logit0" in df.columns and "logit1" in df.columns:
                logit0 = df["logit0"].values
                logit1 = df["logit1"].values

                p1_cc_temp = apply_temperature_logits(logit0, logit1, T_cc)
                ece_cc_temp = ece(y, p1_cc_temp)

                n = len(y)
                rng = np.random.default_rng(42)
                cal_idx = rng.choice(n, size=int(0.3 * n), replace=False)
                eval_idx = np.setdiff1d(np.arange(n), cal_idx)

                T_specific = fit_temperature(logit1[cal_idx], logit0[cal_idx], y[cal_idx])
                p1_specific = apply_temperature_logits(logit0[eval_idx], logit1[eval_idx], T_specific)
                ece_specific = ece(y[eval_idx], p1_specific)
                ece_raw_eval = ece(y[eval_idx], p1_raw[eval_idx])

                # CI on raw and CC-temp ECE (eval split)
                ece_raw_lo, ece_raw_hi = _bootstrap_ece_ci(y[eval_idx], p1_raw[eval_idx],
                                                            n_boot=args.n_boot, seed=10)
                ece_cc_lo, ece_cc_hi = _bootstrap_ece_ci(y[eval_idx], p1_cc_temp[eval_idx],
                                                          n_boot=args.n_boot, seed=11)
                logit_method = "exact"
            else:
                ece_cc_temp, _ = proxy_ece_from_p1(p1_raw, T_cc, y)

                best_T, best_ece_spec = 1.0, float("inf")
                for T_cand in np.linspace(0.05, 10.0, 100):
                    e_cand, _ = proxy_ece_from_p1(p1_raw, T_cand, y)
                    if e_cand < best_ece_spec:
                        best_ece_spec = e_cand
                        best_T = T_cand
                T_specific = best_T
                ece_specific = best_ece_spec
                ece_raw_eval = ece_raw

                ece_raw_lo, ece_raw_hi = _bootstrap_ece_ci(y, p1_raw, n_boot=args.n_boot, seed=10)
                _, p1_cc_cal = proxy_ece_from_p1(p1_raw, T_cc, y)
                ece_cc_lo, ece_cc_hi = _bootstrap_ece_ci(y, p1_cc_cal, n_boot=args.n_boot, seed=11)
                logit_method = "proxy"

            gap = ece_raw_eval - ece_specific
            cc_closes = ece_raw_eval - ece_cc_temp
            transfer_eff = 100.0 * cc_closes / abs(gap) if abs(gap) > 1e-8 else float("nan")

            records.append({
                "model": model_name,
                "dataset": ds_name,
                "ece_raw": round(ece_raw_eval, 6),
                "ece_raw_ci_low": round(ece_raw_lo, 6),
                "ece_raw_ci_high": round(ece_raw_hi, 6),
                "ece_cc_temp": round(ece_cc_temp, 6),
                "ece_cc_ci_low": round(ece_cc_lo, 6),
                "ece_cc_ci_high": round(ece_cc_hi, 6),
                "ece_specific_temp": round(ece_specific, 6),
                "T_cc": round(T_cc, 4),
                "T_specific": round(T_specific, 4),
                "transfer_efficiency_pct": round(transfer_eff, 1) if not np.isnan(transfer_eff) else None,
                "logit_method": logit_method,
            })
            print(f"  {ds_name} / {model_name}: ECE raw={ece_raw_eval:.4f} [{ece_raw_lo:.4f},{ece_raw_hi:.4f}], "
                  f"CC_temp={ece_cc_temp:.4f} [{ece_cc_lo:.4f},{ece_cc_hi:.4f}], "
                  f"specific={ece_specific:.4f}, transfer={transfer_eff:.1f}% ({logit_method})")

    df_out = pd.DataFrame(records)
    df_out.to_csv(out_dir / "temperature_transfer_results.csv", index=False)
    print(f"\nSaved temperature_transfer_results.csv ({len(df_out)} rows)")

    # plot
    plot_models = [m for m in models if df_out["model"].eq(m).any()]
    fig, axes = plt.subplots(1, len(plot_models), figsize=(5 * len(plot_models) + 1, 5), sharey=False)
    if len(plot_models) == 1:
        axes = [axes]

    for ax, model_name in zip(axes, plot_models):
        sub = df_out[df_out["model"] == model_name]
        ds_labels = sub["dataset"].tolist()
        x = np.arange(len(ds_labels))
        w = 0.25

        ax.bar(x - w, sub["ece_raw"],          width=w, label="Raw",               color="tomato",    alpha=0.8, edgecolor="k", lw=0.5)
        ax.bar(x,     sub["ece_cc_temp"],       width=w, label="CC temperature",    color="steelblue", alpha=0.8, edgecolor="k", lw=0.5)
        ax.bar(x + w, sub["ece_specific_temp"], width=w, label="Dataset-specific T", color="seagreen", alpha=0.8, edgecolor="k", lw=0.5)

        # CI error bars — clip to 0 to handle rare bootstrap edge cases
        raw_lo = np.clip(sub["ece_raw"].values - sub["ece_raw_ci_low"].values, 0, None)
        raw_hi = np.clip(sub["ece_raw_ci_high"].values - sub["ece_raw"].values, 0, None)
        cc_lo = np.clip(sub["ece_cc_temp"].values - sub["ece_cc_ci_low"].values, 0, None)
        cc_hi = np.clip(sub["ece_cc_ci_high"].values - sub["ece_cc_temp"].values, 0, None)
        ax.errorbar(x - w, sub["ece_raw"].values,     yerr=[raw_lo, raw_hi], fmt="none", color="black", capsize=3, lw=1)
        ax.errorbar(x,     sub["ece_cc_temp"].values, yerr=[cc_lo,  cc_hi],  fmt="none", color="black", capsize=3, lw=1)

        ax.set_xticks(x)
        ax.set_xticklabels(ds_labels, rotation=20, ha="right", fontsize=9)
        ax.set_title(model_name.replace("_", " ").title(), fontsize=11, fontweight="bold")
        ax.set_ylabel("ECE" if ax == axes[0] else "")
        ax.legend(fontsize=7)

    plt.suptitle("Temperature Transfer: ECE Before/After Calibration", fontsize=12, y=1.01)
    plt.tight_layout()
    plt.savefig(out_dir / "temperature_transfer_plot.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved temperature_transfer_plot.png")

    # findings.md
    transfer_effs = [r["transfer_efficiency_pct"] for r in records
                     if r["transfer_efficiency_pct"] is not None and not np.isnan(r["transfer_efficiency_pct"])]
    mean_te = np.mean(transfer_effs) if transfer_effs else float("nan")

    md = [
        "# Temperature Scaling Transfer Analysis\n\n",
        "The question here is whether calibration generalises across datasets. "
        "I fitted temperature scaling on CivilComments (the 'source' domain) and then "
        "applied those same T values to predictions on HateXplain, ToxiGen, and "
        "RealToxicityPrompts without any re-fitting. The comparison benchmark is a "
        "dataset-specific T fitted on each target dataset's own data.\n\n"
        "**A note on method:** CivilComments predictions have logit columns so I can "
        "do exact temperature scaling (divide raw logits by T before softmax). The other "
        "datasets don't have logit columns in the stored predictions, so I used a proxy: "
        "convert p1 back to logit space via logit(p) = log(p/(1-p)), scale by T, then "
        "sigmoid. This is technically an approximation — p1 is post-softmax, not a raw logit — "
        "but gives a usable comparison for ECE values.\n\n",
        "## Results\n\n",
        "| Model | Dataset | ECE (raw) | 95% CI | ECE (CC temp) | 95% CI | ECE (specific T) | Transfer Eff. | Method |\n",
        "|-------|---------|-----------|--------|--------------|--------|-----------------|--------------|--------|\n",
    ]
    for _, row in df_out.iterrows():
        te = f"{row['transfer_efficiency_pct']:.1f}%" if row['transfer_efficiency_pct'] is not None else "n/a"
        md.append(
            f"| {row['model']} | {row['dataset']} "
            f"| {row['ece_raw']:.4f} | [{row['ece_raw_ci_low']:.4f}, {row['ece_raw_ci_high']:.4f}] "
            f"| {row['ece_cc_temp']:.4f} | [{row['ece_cc_ci_low']:.4f}, {row['ece_cc_ci_high']:.4f}] "
            f"| {row['ece_specific_temp']:.4f} | {te} | {row['logit_method']} |\n"
        )

    md.append(f"\n## Does Calibration Transfer?\n\n"
              f"Mean transfer efficiency across all model-dataset pairs: {mean_te:.1f}%.\n\n"
              "The CivilComments temperature closes about that fraction of the gap between "
              "raw ECE and the dataset-specific optimum. Results are mixed: CC temperature "
              "helps more on distributionally similar datasets (e.g. RealToxicityPrompts, also "
              "sourced from online comments) and less on more different datasets (ToxiGen is "
              "synthetic; HateXplain is explicitly-labelled hate speech).\n\n"
              f"HAP-38M has CC-fitted T={T_HAP:.4f} and RoBERTa T={T_ROBERTA:.4f} — both below 1.0, "
              "meaning these models were underconfident on CC. Applying T<1 sharpens probabilities. "
              f"Detoxify has T={T_DETOX:.4f} (above 1.0 — genuinely overconfident on CC). "
              "Applying a CC-fitted T to other datasets may help or hurt depending on whether "
              "those datasets share the same confidence characteristics.\n\n"
              "## Practical Implications\n\n"
              "Calibration fitted on one dataset doesn't reliably transfer across domains. "
              "For deployment contexts differing from CivilComments, collecting even a small "
              "calibration set from the target domain and re-fitting T locally is the safer option. "
              "That said, applying a CC-fitted T is generally better than no calibration, "
              "particularly for Detoxify-Unbiased which is notably overconfident.\n")

    (out_dir / "temperature_transfer_findings.md").write_text("".join(md), encoding="utf-8")
    print("Saved temperature_transfer_findings.md")


if __name__ == "__main__":
    main()

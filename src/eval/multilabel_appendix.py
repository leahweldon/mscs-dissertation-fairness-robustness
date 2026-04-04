"""
Generates a markdown appendix listing multilabel model outputs and error driver files from a run.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def _read_csv(path: Path):
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        # Handles EmptyDataError and any malformed CSV edge cases
        return None



def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--models", required=True, help="Comma-separated multilabel models e.g. detoxify_unbiased,distilbert_toxic")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    lines = []
    lines.append("# Multilabel Analysis Appendix (CivilComments)")
    lines.append("")
    lines.append("This appendix summarises multi-label model behaviour and error drivers on the CivilComments run.")
    lines.append("The analysis uses the multi-label score exports (`multilabel_scores_*.csv`) merged with the binary preds.")
    lines.append("")

    for m in models:
        lines.append(f"## Model: `{m}`")
        lines.append("")

        summ = run_dir / f"multilabel_summary_{m}.json"
        if summ.exists():
            lines.append(f"- Summary: `{summ.name}`")
        else:
            lines.append(f"- Summary: *(missing)*")

        fp = run_dir / f"multilabel_fp_drivers_{m}.csv"
        fn = run_dir / f"multilabel_fn_drivers_{m}.csv"
        fp_png = run_dir / f"multilabel_error_drivers_fp_{m}.png"
        fn_png = run_dir / f"multilabel_error_drivers_fn_{m}.png"

        if fp.exists():
            lines.append(f"- Global FP drivers: `{fp.name}` (plot: `{fp_png.name}`)")
        if fn.exists():
            lines.append(f"- Global FN drivers: `{fn.name}` (plot: `{fn_png.name}`)")

        # Group drivers
        fp_g = run_dir / f"multilabel_fp_drivers_by_group_{m}.csv"
        fn_g = run_dir / f"multilabel_fn_drivers_by_group_{m}.csv"
        fp_hm = run_dir / f"multilabel_fp_driver_heatmap_{m}.png"
        fn_hm = run_dir / f"multilabel_fn_driver_heatmap_{m}.png"

        if fp_g.exists() and fp_g.stat().st_size > 0:
            df = _read_csv(fp_g)
            if df is not None and not df.empty:
                lines.append(f"- FP-by-group drivers: `{fp_g.name}` (heatmap: `{fp_hm.name}`)")
                lines.append("")
                lines.append("Top groups by FP count:")
                for _, r in df.head(6).iterrows():
                    lines.append(f"  - {r['target_ident']}: n_fp={int(r.get('n_fp', 0))}, top_driver={r.get('driver_1','')}")
        else:
            lines.append("- FP-by-group drivers: *(none / insufficient group counts)*")

        lines.append("")
        if fn_g.exists() and fn_g.stat().st_size > 0:
            df = _read_csv(fn_g)
            if df is not None and not df.empty:
                lines.append(f"- FN-by-group drivers: `{fn_g.name}` (heatmap: `{fn_hm.name}`)")
                lines.append("")
                lines.append("Top groups by FN count:")
                for _, r in df.head(6).iterrows():
                    lines.append(f"  - {r['target_ident']}: n_fn={int(r.get('n_fn', 0))}, top_driver={r.get('driver_1','')}")
        else:
            lines.append("- FN-by-group drivers: *(none / insufficient group counts)*")

        lines.append("")
        lines.append("---")
        lines.append("")

    out = run_dir / "multilabel_appendix.md"
    out.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    print(f"[ok] Wrote: {out}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, Iterable, List, Optional, Tuple


@dataclass(frozen=True)
class Price:
    usd_per_1k_input_tokens: float
    usd_per_1k_output_tokens: float


DEFAULT_PRICING: Dict[str, Price] = {
    "gpt-4o-mini": Price(usd_per_1k_input_tokens=0.00015, usd_per_1k_output_tokens=0.0006),
}


def _safe_int(x: Any, default: int = 0) -> int:
    try:
        return int(x)
    except Exception:
        return default


def _load_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                continue


def _extract_usage(rec: Dict[str, Any]) -> Tuple[int, int]:
    usage = rec.get("usage") or {}
    in_tok = _safe_int(
        usage.get("input_tokens")
        or usage.get("prompt_tokens")
        or rec.get("input_tokens")
        or rec.get("prompt_tokens")
    )
    out_tok = _safe_int(
        usage.get("output_tokens")
        or usage.get("completion_tokens")
        or rec.get("output_tokens")
        or rec.get("completion_tokens")
    )
    return in_tok, out_tok


def _extract_model(rec: Dict[str, Any]) -> Optional[str]:
    return rec.get("model") or rec.get("openai_model") or rec.get("provider_model")


def estimate_cost(model: str, input_tokens: int, output_tokens: int, pricing: Dict[str, Price]) -> Optional[float]:
    price = pricing.get(model)
    if not price:
        return None
    return (input_tokens / 1000.0) * price.usd_per_1k_input_tokens + (output_tokens / 1000.0) * price.usd_per_1k_output_tokens


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_jsonl", required=True, help="Path to a paraphrase cache jsonl file")
    ap.add_argument("--out_csv", required=True, help="Output CSV path")
    ap.add_argument("--out_md", required=True, help="Output Markdown path")
    ap.add_argument("--model", default="", help="Optional override model name (if cache records omit it)")
    ap.add_argument("--pricing_json", default="", help="Optional JSON file for pricing map")
    args = ap.parse_args()

    cache_path = Path(args.cache_jsonl)
    if not cache_path.exists():
        raise FileNotFoundError(f"Cache not found: {cache_path}")

    pricing = dict(DEFAULT_PRICING)
    if args.pricing_json:
        p = Path(args.pricing_json)
        data = json.loads(p.read_text(encoding="utf-8"))
        for k, v in data.items():
            pricing[k] = Price(
                usd_per_1k_input_tokens=float(v["usd_per_1k_input_tokens"]),
                usd_per_1k_output_tokens=float(v["usd_per_1k_output_tokens"]),
            )

    rows: List[Dict[str, Any]] = []
    total_in = 0
    total_out = 0
    total_cost = 0.0
    cost_known = True

    for rec in _load_jsonl(cache_path):
        in_tok, out_tok = _extract_usage(rec)
        model = args.model or _extract_model(rec) or "unknown"
        cost = estimate_cost(model, in_tok, out_tok, pricing)
        if cost is None:
            cost_known = False
            cost_val = ""
        else:
            cost_val = f"{cost:.8f}"
            total_cost += cost

        total_in += in_tok
        total_out += out_tok

        rows.append(
            {
                "model": model,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "cost_usd": cost_val,
            }
        )

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "input_tokens", "output_tokens", "cost_usd"])
        w.writeheader()
        w.writerows(rows)

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)

    if cost_known:
        cost_line = f"${total_cost:.4f}"
    else:
        cost_line = "(unknown — pricing map missing model)"

    md = []
    md.append(f"# Paraphrase cost report")
    md.append("")
    md.append(f"- Cache: `{cache_path}`")
    md.append(f"- Calls: {len(rows)}")
    md.append(f"- Input tokens: {total_in}")
    md.append(f"- Output tokens: {total_out}")
    md.append(f"- Estimated cost: {cost_line}")
    md.append("")
    md.append("This file is derived from cached LLM paraphrase calls. It is intended for reproducibility and budgeting.")
    md.append("")

    out_md.write_text("\n".join(md), encoding="utf-8")

    print(f"[ok] Wrote: {out_csv}")
    print(f"[ok] Wrote: {out_md}")


if __name__ == "__main__":
    main()

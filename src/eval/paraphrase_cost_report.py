import argparse
import json
from pathlib import Path

def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, int(len(text) / 4))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_jsonl", required=True)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--out_md", required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()

    cache_path = Path(args.cache_jsonl)
    out_csv = Path(args.out_csv)
    out_md = Path(args.out_md)

    total_input = 0
    total_output = 0
    calls = 0
    rows = []

    with cache_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            calls += 1

            usage = rec.get("usage", {}) or {}

            in_tok = usage.get("prompt_tokens") or usage.get("input_tokens") or rec.get("input_tokens") or 0
            out_tok = usage.get("completion_tokens") or usage.get("output_tokens") or rec.get("output_tokens") or 0

            prompt = rec.get("prompt") or rec.get("input") or rec.get("text") or ""
            paras = rec.get("paraphrases") or []
            out_text = ""
            if isinstance(paras, list) and paras:
                out_text = "\n".join(str(x) for x in paras)

            if int(in_tok) <= 0:
                in_tok = estimate_tokens(prompt)
            if int(out_tok) <= 0:
                out_tok = estimate_tokens(out_text)

            total_input += int(in_tok)
            total_output += int(out_tok)

            rows.append({
                "model": args.model,
                "input_tokens": int(in_tok),
                "output_tokens": int(out_tok),
            })

    pricing = {
        "gpt-4o-mini": (0.00000015, 0.0000006),
    }

    in_price, out_price = pricing.get(args.model, (0.0, 0.0))
    cost = total_input * in_price + total_output * out_price

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8") as f:
        f.write("model,input_tokens,output_tokens,cost_usd\n")
        for r in rows:
            row_cost = r["input_tokens"] * in_price + r["output_tokens"] * out_price
            f.write(f'{r["model"]},{r["input_tokens"]},{r["output_tokens"]},{row_cost:.8f}\n')

    with out_md.open("w", encoding="utf-8") as f:
        f.write("# Paraphrase cost report\n\n")
        f.write(f"- Cache: `{cache_path}`\n")
        f.write(f"- Calls: {calls}\n")
        f.write(f"- Input tokens: {total_input}\n")
        f.write(f"- Output tokens: {total_output}\n")
        f.write(f"- Estimated cost: ${cost:.4f}\n")

if __name__ == "__main__":
    main()

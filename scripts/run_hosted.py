"""Ask Adaption-hosted giant models the same test questions, for comparison with our 2B model.

Same questions (data/test.jsonl), same system prompt as run_hf.py, same output format, so
scripts/evaluate.py scores every model identically. Reasoning is turned off ("none") where the
model allows it, like for our model; pass --reasoning low/medium to give them a thinking budget.

Resumable: ids already in the output file are skipped.

Usage: python scripts/run_hosted.py --model qwen3.5-397b [--limit 5] [--workers 8]
       -> results/hosted_<model>.jsonl
"""
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.argv_backup = sys.argv
sys.path.insert(0, str(ROOT / "scripts"))
from adaption_train import Adaption  # noqa: E402  (also loads ADAPTION_API_KEY from .env)
from run_hf import SYSTEM  # noqa: E402  (identical system prompt)

lock = threading.Lock()
usage = {"in": 0, "out": 0}


def ask(client, model, question, reasoning, max_tokens):
    kwargs = dict(model=model, max_tokens=max_tokens,
                  messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}])
    if reasoning:
        kwargs["reasoning_effort"] = reasoning
    for attempt in range(5):
        try:
            r = client.chat.completions.create(**kwargs)
            u = getattr(r, "usage", None)
            if u:
                with lock:
                    usage["in"] += getattr(u, "prompt_tokens", 0) or 0
                    usage["out"] += getattr(u, "completion_tokens", 0) or 0
            return r.choices[0].message.content or ""
        except Exception as e:  # rate limits / transient errors: back off and retry
            if "reasoning_effort" in str(e) and "reasoning_effort" in kwargs:
                kwargs.pop("reasoning_effort")  # model doesn't support the knob
                continue
            if attempt == 4:
                return f"[ERROR] {type(e).__name__}: {str(e)[:200]}"
            time.sleep(2 ** attempt)


def read_rows(path):
    """Valid rows only; skips lines garbled by two processes writing at once."""
    rows = []
    if path.exists():
        for line in open(path, encoding="utf-8"):
            try:
                r = json.loads(line)
                if isinstance(r, dict) and "id" in r and "prediction" in r:
                    rows.append(r)
            except json.JSONDecodeError:
                pass
    return rows


def clean(path):
    """Rewrite the file with one valid row per id (a real answer beats an [ERROR] row)."""
    if not path.exists():
        return
    best = {}
    for r in read_rows(path):
        if r["id"] not in best or best[r["id"]]["prediction"].startswith("[ERROR]"):
            best[r["id"]] = r
    with open(path, "w", encoding="utf-8") as f:
        for r in best.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--reasoning", default="none", help="none|low|medium|high, or '' to omit")
    ap.add_argument("--max-tokens", type=int, default=300)
    ap.add_argument("--tag", default="", help="suffix for the output file, e.g. 'reasoning'")
    args = ap.parse_args()

    tests = [json.loads(l) for l in open(ROOT / "data" / "test.jsonl", encoding="utf-8") if l.strip()]
    if args.limit:
        tests = tests[: args.limit]
    out_path = ROOT / "results" / f"hosted_{args.model}{'_' + args.tag if args.tag else ''}.jsonl"
    clean(out_path)
    done = {r["id"] for r in read_rows(out_path) if not r["prediction"].startswith("[ERROR]")}
    todo = [t for t in tests if t["id"] not in done]
    print(f"{args.model}: {len(todo)} to ask ({len(done)} already done)", flush=True)

    client = Adaption()
    n = 0
    with open(out_path, "a", encoding="utf-8") as out, ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(ask, client, args.model, t["question"], args.reasoning, args.max_tokens): t for t in todo}
        for f in as_completed(futs):
            t = futs[f]
            pred = f.result()
            with lock:
                out.write(json.dumps({"id": t["id"], "prediction": pred}, ensure_ascii=False) + "\n")
                out.flush()
                n += 1
                if n % 50 == 0 or n == len(todo):
                    print(f"[{n}/{len(todo)}] tokens in={usage['in']} out={usage['out']}", flush=True)
    print(f"done -> {out_path.name}; tokens in={usage['in']} out={usage['out']}")


if __name__ == "__main__":
    main()

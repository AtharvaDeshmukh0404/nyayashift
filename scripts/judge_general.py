"""Score answers to data/general_eval.jsonl (150 everyday questions with human reference answers).

Two measures per answer file:
  correct  - a large hosted model (Adaption inference) judges whether the answer agrees with the
             human reference answer from Dolly-15k. Same judge, same prompt for every model.
  leak     - answers that mention BNS/IPC/"formerly", i.e. the legal answer style bleeding into
             general questions (the side effect seen in run 3). Pure regex, no judge.

Judge verdicts are cached in results/judge_cache.jsonl so re-runs are free.

Usage: python scripts/judge_general.py results/geval_base.jsonl results/geval_run3.jsonl ...
"""
import hashlib
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from adaption_train import Adaption  # noqa: E402  (loads ADAPTION_API_KEY from .env)

JUDGE = "gemma-4-31b-it"
CACHE = ROOT / "results" / "judge_cache.jsonl"
LEAK = re.compile(r"\b(BNS|IPC|Bharatiya Nyaya|Penal Code)\b|\bformerly\b", re.I)
PROMPT = """You are grading an answer to a general-knowledge question.

Question: {q}
Reference answer (written by a human): {ref}
Answer to grade: {ans}

Is the answer to grade correct and consistent with the reference? Minor extra detail is fine;
factual errors, contradictions, nonsense, or irrelevant content are not. For open-ended questions,
accept any reasonable, on-topic answer. Reply with exactly one word: YES or NO."""

lock = threading.Lock()


def key(q, a):
    return hashlib.sha1(f"{JUDGE}\n{q}\n{a}".encode()).hexdigest()


def judge(client, cache, q, ref, ans):
    k = key(q, ans)
    if k in cache:
        return cache[k]
    for _ in range(4):
        try:
            r = client.chat.completions.create(model=JUDGE, max_tokens=5, messages=[
                {"role": "user", "content": PROMPT.format(q=q, ref=ref, ans=ans[:2000])}])
            v = (r.choices[0].message.content or "").strip().upper().startswith("YES")
            break
        except Exception:
            v = None
    if v is not None:
        with lock:
            cache[k] = v
            with open(CACHE, "a", encoding="utf-8") as f:
                f.write(json.dumps({"k": k, "v": v}) + "\n")
    return v


def main():
    gold = [json.loads(l) for l in open(ROOT / "data" / "general_eval.jsonl", encoding="utf-8")]
    cache = {}
    if CACHE.exists():
        cache = {json.loads(l)["k"]: json.loads(l)["v"] for l in open(CACHE, encoding="utf-8") if l.strip()}
    client = Adaption()
    for path in sys.argv[1:]:
        preds = {json.loads(l)["id"]: json.loads(l)["prediction"] for l in open(path, encoding="utf-8")}
        with ThreadPoolExecutor(8) as ex:
            verdicts = list(ex.map(lambda g: judge(client, cache, g["question"], g["reference"],
                                                   preds.get(g["id"], "")), gold))
        ok = sum(v is True for v in verdicts)
        err = sum(v is None for v in verdicts)
        leak = sum(bool(LEAK.search(preds.get(g["id"], ""))) for g in gold)
        print(f"{Path(path).name:28s} correct {ok}/{len(gold)} ({100 * ok / len(gold):.1f}%)  "
              f"legal-style leaks {leak}/{len(gold)}" + (f"  judge errors {err}" if err else ""))


if __name__ == "__main__":
    main()

"""General-knowledge "replay" data for run 4, to stop the model forgetting how to answer
everyday questions (catastrophic forgetting seen in run 3: made-up "(...; formerly ...)" notes).

Source: databricks/databricks-dolly-15k (CC BY-SA 3.0), human-written prompts.
  hf download databricks/databricks-dolly-15k databricks-dolly-15k.jsonl --repo-type dataset --local-dir data/external

Outputs (disjoint, seeded):
  data/replay_prompts.jsonl  1,500 prompts; the BASE Qwen3.5-2B answers them (self-distillation),
                             so training keeps the base model's own behaviour.
  data/general_eval.jsonl    150 held-out open_qa/general_qa prompts with Dolly's human reference
                             answers, for a bigger general-ability check than the 20 in general_qs.jsonl.

Exclusions: anything legal (so replay can't teach law facts) and anything touching the topics of the
20 questions in data/general_qs.jsonl (so that check stays clean).
"""
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "external" / "databricks-dolly-15k.jsonl"
N_TRAIN, N_EVAL, SEED = 3500, 150, 2027  # 1500 for run 4; extended (prefix-stable) for run 6

LEGAL = re.compile(r"\b(law|laws|legal|ipc|bns|penal|section|court|crime|criminal|police|offen[cs]e|"
                   r"sanhita|judge|lawyer|statute|act|constitution)\b", re.I)
EVAL20_TOPICS = re.compile(r"romeo|shakespeare|capital of france|leap year|photosynth|largest planet|jupiter|"
                           r"symbol for gold|nehru|prime minister of india|independen|square root|synonym|"
                           r"japan.*currency|currency of japan|pumps blood|kilomet|longest river|ambedkar|"
                           r"\bcpu\b|17 multiplied|boiling point", re.I)


def prompt_of(r):
    ctx = (r.get("context") or "").strip()
    return f"{r['instruction'].strip()}\n\n{ctx}" if ctx else r["instruction"].strip()


def main():
    rows = [json.loads(l) for l in open(SRC, encoding="utf-8") if l.strip()]
    ok = []
    for r in rows:
        p = prompt_of(r)
        if len(p) > 1500 or len(r["instruction"]) < 10:
            continue
        if LEGAL.search(p) or LEGAL.search(r.get("response", "")) or EVAL20_TOPICS.search(p):
            continue
        ok.append(r)
    random.Random(SEED).shuffle(ok)

    seen = set()
    def uniq(r):
        k = re.sub(r"\W+", " ", r["instruction"].lower()).strip()
        if k in seen:
            return False
        seen.add(k)
        return True

    evals = [r for r in ok if r["category"] in ("open_qa", "general_qa") and not r.get("context")
             and len(r["response"]) < 600 and uniq(r)][:N_EVAL]
    eval_ids = {id(r) for r in evals}
    train = [r for r in ok if id(r) not in eval_ids and uniq(r)][:N_TRAIN]

    with open(ROOT / "data" / "general_eval.jsonl", "w", encoding="utf-8") as f:
        for i, r in enumerate(evals):
            f.write(json.dumps({"id": f"geval-{i:03d}", "question": r["instruction"].strip(),
                                "reference": r["response"].strip(), "category": r["category"]},
                               ensure_ascii=False) + "\n")
    with open(ROOT / "data" / "replay_prompts.jsonl", "w", encoding="utf-8") as f:
        for i, r in enumerate(train):
            f.write(json.dumps({"id": f"rep-{i:04d}", "question": prompt_of(r), "category": r["category"]},
                               ensure_ascii=False) + "\n")

    # leakage checks
    tq = {json.loads(l)["question"] for l in open(ROOT / "data" / "replay_prompts.jsonl", encoding="utf-8")}
    eq = {json.loads(l)["question"] for l in open(ROOT / "data" / "general_eval.jsonl", encoding="utf-8")}
    g20 = {json.loads(l)["question"] for l in open(ROOT / "data" / "general_qs.jsonl", encoding="utf-8")}
    assert not (tq & eq) and not (tq & g20) and not (eq & g20)
    from collections import Counter
    print(f"replay prompts: {len(train)}  {dict(Counter(r['category'] for r in train))}")
    print(f"general eval:   {len(evals)}  {dict(Counter(r['category'] for r in evals))}")


if __name__ == "__main__":
    main()

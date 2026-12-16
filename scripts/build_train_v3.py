"""Run 4 training data = train_v2.csv (all legal rows, unchanged) + general replay rows.

Replay rows: prompts from data/replay_prompts.jsonl answered by the BASE Qwen3.5-2B
(data/replay_answers.jsonl, made with scripts/run_hf.py --batch). Answers that were cut off
at max_new_tokens, empty, or that mention BNS/IPC are dropped.

Output: data/train_v3.csv (prompt, completion)
"""
import csv
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEGALISH = re.compile(r"\b(BNS|IPC|Bharatiya Nyaya|Penal Code)\b", re.I)


def main():
    with open(ROOT / "data" / "train_v2.csv", encoding="utf-8", newline="") as f:
        legal = [(r["prompt"], r["completion"]) for r in csv.DictReader(f)]
    prompts = {json.loads(l)["id"]: json.loads(l)["question"]
               for l in open(ROOT / "data" / "replay_prompts.jsonl", encoding="utf-8")}
    replay, dropped = [], {"cut_off": 0, "empty": 0, "legal": 0}
    for l in open(ROOT / "data" / "replay_answers.jsonl", encoding="utf-8"):
        r = json.loads(l)
        ans = r["prediction"].strip()
        if not r.get("finished", True):
            dropped["cut_off"] += 1
        elif not ans:
            dropped["empty"] += 1
        elif LEGALISH.search(ans):
            dropped["legal"] += 1
        else:
            replay.append((prompts[r["id"]], ans))

    # leakage: no test / robustness / general-eval question may appear in training
    held = set()
    for name in ("test.jsonl", "robust_messy.jsonl", "general_qs.jsonl", "general_eval.jsonl"):
        held |= {json.loads(l)["question"] for l in open(ROOT / "data" / name, encoding="utf-8")}
    assert not ({p for p, _ in legal + replay} & held), "held-out question found in training data"

    rows = legal + replay
    random.Random(4).shuffle(rows)
    with open(ROOT / "data" / "train_v3.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prompt", "completion"])
        w.writerows(rows)
    print(f"legal {len(legal)} + replay {len(replay)} (dropped {dropped}) = {len(rows)} rows -> data/train_v3.csv")


if __name__ == "__main__":
    main()

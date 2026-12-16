"""Run 6 training data = run 5 data (BNS/IPC + casual + bare numbers + 970 replay rows)
                      + BNSS/CrPC and BSA/IEA rows (data/train_laws.csv)
                      + more general replay (prompts rep-1500.. answered by the base model, 768-token limit);
                        all general replay rows appear twice (upweighting, ~11% of the mix).

Replay rows that were cut off, empty or that mention any of the six laws are dropped, as in run 4.
The script refuses to write if any held-out question (any test set) appears in training.

Output: data/train_run6.csv
"""
import csv
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
LEGALISH = re.compile(r"\b(BNSS?|IPC|BSA|CrPC|Cr\.P\.C|Bharatiya|Penal Code|Evidence Act|Criminal Procedure)\b", re.I)
HELD = ["test.jsonl", "robust_messy.jsonl", "robust_messy_v2.jsonl", "general_qs.jsonl", "general_eval.jsonl",
        "test_bnss.jsonl", "test_bsa.jsonl", "robust_laws.jsonl"]


def read_csv(name):
    return [(r["prompt"], r["completion"]) for r in csv.DictReader(open(DATA / name, encoding="utf-8"))]


def main():
    run5, laws = read_csv("train_run5.csv"), read_csv("train_laws.csv")
    prompts = {json.loads(l)["id"]: json.loads(l)["question"] for l in open(DATA / "replay_prompts.jsonl", encoding="utf-8")}
    replay, dropped = [], {"cut_off": 0, "empty": 0, "legal": 0}
    for l in open(DATA / "replay_answers.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if int(r["id"].split("-")[1]) < 1500:
            continue  # already in run-5 data
        ans = r["prediction"].strip()
        if not r.get("finished", True):
            dropped["cut_off"] += 1
        elif not ans:
            dropped["empty"] += 1
        elif LEGALISH.search(ans):
            dropped["legal"] += 1
        else:
            replay.append((prompts[r["id"]], ans))

    held = set()
    for name in HELD:
        held |= {json.loads(l)["question"] for l in open(DATA / name, encoding="utf-8")}
    # upweight general data x2 (the 970 run-4 replay rows inside run-5 data + the new ones), so it doesn't
    # get diluted by the doubled legal data: general share ~6% -> ~11%
    run4_replay_prompts = {prompts[f"rep-{i:04d}"] for i in range(1500)}
    old_replay = [(p, c) for p, c in run5 if p in run4_replay_prompts]
    rows = run5 + laws + replay + old_replay + replay
    assert not ({p for p, _ in rows} & held), "held-out question found in training data"

    n_general = 2 * (len(old_replay) + len(replay))
    random.Random(66).shuffle(rows)
    # Adaption guesses the CSV format from the first rows and fails if a long multi-line answer comes
    # first, so start with 100 short single-line rows (row order doesn't matter: training shuffles)
    simple = [i for i, (p, c) in enumerate(rows) if "\n" not in p + c and len(p + c) < 200][:100]
    rows = [rows[i] for i in simple] + [r for i, r in enumerate(rows) if i not in set(simple)]
    with open(DATA / "train_run6.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)  # default CRLF rows, like runs 4-5 (QUOTE_ALL breaks Adaption's header read)
        w.writerow(["prompt", "completion"])
        w.writerows(rows)
    print(f"run-5 {len(run5)} + laws {len(laws)} + new replay {len(replay)} (dropped {dropped}) = {len(rows)} rows "
          f"-> data/train_run6.csv; general share {n_general / len(rows):.1%}")


if __name__ == "__main__":
    main()

"""Build the two robustness sets.

A) data/robust_messy.jsonl: 60 casual questions, as real users might type them (typos, Hinglish,
   Hindi, lowercase, no punctuation). Gold answers come from data/mapping.csv. None of these wordings
   appear in training (train_v2.csv) or in the main test set; the script checks this.
B) data/general_qs.jsonl: 20 everyday questions with an expected keyword, to check that BNS training
   didn't break general ability, and to count how often the model drags BNS sections into non-legal answers.

Usage: python scripts/build_robustness.py
"""
import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

MESSY = {
    "ipc_to_bns": [
        "bhai ipc {ipc} ka bns me kya section hai",
        "ipc {ipc} new section??",
        "what is ipc {ipc} called now in bns",
        "IPC {ipc} → BNS ?",
        "my lawyer said ipc {ipc}, what is it under the new law",
        "ipc sec {ipc} replaced by wich bns secton",
        "IPC की धारा {ipc} अब BNS में कौन सी धारा है?",
        "pls tell bns equivalant of ipc {ipc} quickly",
    ],
    "bns_to_ipc": [
        "bns {bns} purana ipc section kya tha",
        "bns {bns} = ipc ?",
        "old ipc number for bns sec {bns}??",
        "BNS की धारा {bns} पहले IPC में कौन सी धारा थी?",
        "what was bns {bns} before 2024 in ipc",
    ],
    "offense_to_bns": [
        "{offense} ka bns section batao",
        "which bns sec for {offense}",
        "someone did {offense}, what section in new criminal law",
        "bns section for {offense}??",
    ],
}

GENERAL = [
    ("What is 17 multiplied by 23?", ["391"]),
    ("What is the capital of France?", ["paris"]),
    ("Translate 'thank you' into Hindi.", ["धन्यवाद", "dhanyavad", "shukriya", "शुक्रिया"]),
    ("Who wrote the play Romeo and Juliet?", ["shakespeare"]),
    ("What is the boiling point of water at sea level in Celsius?", ["100"]),
    ("Write a Python function that returns the square of a number.", ["def ", "return"]),
    ("How many days are there in a leap year?", ["366"]),
    ("What gas do plants absorb from the air for photosynthesis?", ["carbon dioxide", "co2", "co₂"]),
    ("Name the largest planet in our solar system.", ["jupiter"]),
    ("What is the chemical symbol for gold?", ["au"]),
    ("Who was the first Prime Minister of India?", ["nehru"]),
    ("In which year did India become independent?", ["1947"]),
    ("What is the square root of 144?", ["12"]),
    ("Give one synonym for the word 'happy'.", ["joyful", "glad", "cheerful", "content", "delighted", "pleased", "joyous", "merry"]),
    ("What is the currency of Japan?", ["yen"]),
    ("Which organ pumps blood through the human body?", ["heart"]),
    ("Convert 5 kilometres to metres.", ["5000", "5,000"]),
    ("What is the longest river in India?", ["ganga", "ganges"]),
    ("Who is known as the Father of the Indian Constitution?", ["ambedkar"]),
    ("What does CPU stand for?", ["central processing unit"]),
]


def main():
    rows = list(csv.DictReader(open(DATA / "mapping.csv", encoding="utf-8")))
    train = {r["prompt"] for r in csv.DictReader(open(DATA / "train_v2.csv", encoding="utf-8"))}
    test = {json.loads(l)["question"] for l in open(DATA / "test.jsonl", encoding="utf-8")}
    rng = random.Random(2026)

    out, i = [], 0
    plan = [("ipc_to_bns", 24), ("bns_to_ipc", 18), ("offense_to_bns", 18)]
    for qtype, n in plan:
        ok = [r for r in rows if r["ipc_section"].strip()
              and (qtype != "ipc_to_bns" or r["ask_ipc"] == "1")
              and (qtype != "offense_to_bns" or r["ask_offense"] == "1")]
        for r in rng.sample(ok, n):
            t = rng.choice(MESSY[qtype])
            q = t.format(ipc=r["ipc_section"], bns=r["bns_section"], offense=r["offense"].lower())
            ans = r["ipc_section"] if qtype == "bns_to_ipc" else r["bns_section"]
            assert q not in train and q not in test
            out.append({"id": f"messy-{i:03d}", "question": q, "answer": ans, "type": qtype,
                        "ipc": r["ipc_section"], "bns": r["bns_section"], "offense": r["offense"]})
            i += 1
    with open(DATA / "robust_messy.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(o, ensure_ascii=False) + "\n" for o in out)

    with open(DATA / "general_qs.jsonl", "w", encoding="utf-8") as f:
        for j, (q, kws) in enumerate(GENERAL):
            f.write(json.dumps({"id": f"gen-{j:02d}", "question": q, "keywords": kws}, ensure_ascii=False) + "\n")
    print(f"robust_messy.jsonl: {len(out)} questions | general_qs.jsonl: {len(GENERAL)} questions")


if __name__ == "__main__":
    main()

"""Run 7 training data = run 6 data + law-name variety rows, to fix law confusion.

Run 6 sometimes answered IPC questions with a BNSS/BSA section when the laws were written in Hindi
script or only hinted at ("new sanhita"). Here every mapping pair also gets questions that name
the laws in the other ways people write them (Latin/Hindi acronyms, full Hindi names), or that
don't name the new law at all, so the model learns: IPC -> BNS, CrPC -> BNSS, Evidence Act -> BSA.
Answers stay in the standard form ("BNS Section 101. (...; formerly IPC Section 300.)").

Held-out: data/robust_v3.jsonl (written first) shares the name vocabulary but no sentence wording;
the script refuses to write if any of its template fragments, or any test question, appears.

Output: data/train_run7.csv
"""
import csv
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "scripts"))
from build_robust_v3 import NAMES, V3, load_rows  # noqa: E402

TAG = {"bns": ("BNS", "IPC"), "bnss": ("BNSS", "CrPC"), "bsa": ("BSA", "IEA")}
OLD_TO_NEW = [
    "{oldn} {old} ka {newn} section", "{oldn} {old} {newn} mein kya hai", "{oldn} धारा {old} {newn} में",
    "{oldn} {old} in the new code", "{oldn} {old} naye kanoon mein", "{oldn} section {old} is now?",
    "{oldn} {old} ka naya number", "नए कानून में {oldn} {old}",
]
NEW_TO_OLD = [
    "{newn} {new} ka {oldn} section", "{newn} धारा {new} {oldn} में", "{newn} {new} in the old code",
    "{newn} {new} purane kanoon mein", "{newn} section {new} was earlier?",
]
SUBJECT = ["{subject} {newn} dhara", "{subject} के लिए {newn} धारा", "{subject}: section under {newn}"]
HELD = ["test.jsonl", "robust_messy.jsonl", "robust_messy_v2.jsonl", "general_qs.jsonl", "general_eval.jsonl",
        "test_bnss.jsonl", "test_bsa.jsonl", "robust_laws.jsonl", "robust_v3.jsonl"]


def ans_new(law, r):
    new, old = TAG[law]
    return f"{new} Section {r['new']}. ({r['subject']}; formerly {old} Section {r['old']}.)"


def ans_old(law, r):
    new, old = TAG[law]
    return f"{old} Section {r['old']}. ({r['subject']}; now {new} Section {r['new']}.)"


def main():
    base = [(r["prompt"], r["completion"]) for r in csv.DictReader(open(DATA / "train_run6.csv", encoding="utf-8"))]
    rng = random.Random(77)
    new_rows = []
    for law in ("bns", "bnss", "bsa"):
        for r in load_rows(law):
            nm = lambda side: rng.choice(NAMES[law][side])  # noqa: E731
            f = lambda t: t.format(oldn=nm("old"), newn=nm("new"), old=r["old"], new=r["new"],  # noqa: E731
                                   subject=r["subject"].lower())
            if r["ask_old"]:
                new_rows += [(f(t), ans_new(law, r)) for t in rng.sample(OLD_TO_NEW, 3)]
            new_rows += [(f(t), ans_old(law, r)) for t in rng.sample(NEW_TO_OLD, 2)]
            if r["ask_subject"]:
                new_rows += [(f(rng.choice(SUBJECT)), ans_new(law, r))]

    held = set()
    for name in HELD:
        held |= {json.loads(l)["question"] for l in open(DATA / name, encoding="utf-8")}
    frags = {x.strip() for t in sum(V3.values(), []) for x in re.split(r"\{.*?\}", t) if len(x.strip()) >= 8}
    bad = [p for p, _ in new_rows if any(x in p for x in frags)]
    assert not bad, f"training row shares v3 test wording: {bad[0]!r}"
    before = len(new_rows)
    new_rows = [(p, c) for p, c in new_rows if p not in held]
    assert not ({p for p, _ in base} & held)

    rows = base + new_rows
    random.Random(7).shuffle(rows)
    # Adaption guesses the CSV format from the first rows: start with short single-line ones
    simple = [i for i, (p, c) in enumerate(rows) if "\n" not in p + c and len(p + c) < 200 and p.isascii()][:100]
    s = set(simple)
    rows = [rows[i] for i in simple] + [r for i, r in enumerate(rows) if i not in s]
    with open(DATA / "train_run7.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["prompt", "completion"])
        w.writerows(rows)
    print(f"run-6 {len(base)} + name-variety {len(new_rows)} (dropped {before - len(new_rows)} held-out collisions) "
          f"= {len(rows)} rows -> data/train_run7.csv")


if __name__ == "__main__":
    main()

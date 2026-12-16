"""Fresh casual test set v3 for run 7 (data/robust_v3.jsonl), covering all three laws.

Why: robust_messy_v2's misses were inspected while designing run 7, so it is no longer a clean test.
This set was written BEFORE the run-7 training templates; build_train_run7.py refuses to write
training rows that share its sentence wording.

What it tests: casual questions where the laws are named in different ways (Latin acronyms, Hindi
script acronyms, full Hindi names) or not named on the new side at all ("new section?"), so the
model must infer the right new law from the old one (IPC->BNS, CrPC->BNSS, Evidence Act->BSA).
Name vocabularies are shared with training (they are the words people really use); the sentence
templates are not.

Usage: python scripts/build_robust_v3.py
"""
import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

NAMES = {  # how people write each law (shared vocabulary with training)
    "bns": {"old": ["IPC", "ipc", "आईपीसी", "भारतीय दंड संहिता", "Indian Penal Code", "I.P.C."],
            "new": ["BNS", "bns", "बीएनएस", "भारतीय न्याय संहिता", "Nyaya Sanhita"]},
    "bnss": {"old": ["CrPC", "crpc", "सीआरपीसी", "दंड प्रक्रिया संहिता", "Cr.P.C.", "criminal procedure code"],
             "new": ["BNSS", "bnss", "बीएनएसएस", "भारतीय नागरिक सुरक्षा संहिता", "Nagarik Suraksha Sanhita"]},
    "bsa": {"old": ["IEA", "Evidence Act", "एविडेंस एक्ट", "Indian Evidence Act", "evidence act"],
            "new": ["BSA", "bsa", "बीएसए", "Sakshya Adhiniyam", "Bharatiya Sakshya Adhiniyam"]},
}
MAPS = {"bns": ("mapping.csv", "ipc_section", "bns_section", "offense", "ask_ipc", "ask_offense"),
        "bnss": ("mapping_bnss.csv", "old_section", "new_section", "subject", "ask_old", "ask_subject"),
        "bsa": ("mapping_bsa.csv", "old_section", "new_section", "subject", "ask_old", "ask_subject")}

V3 = {
    "old_to_new": [
        "{oldn} {old} ko ab {newn} me kya bolte hai",
        "FIR mein {oldn} {old} likha hai, {newn} ka number?",
        "{oldn} की धारा {old} के बदले नई धारा",
        "hey, {oldn} {old} -> new section?",
    ],
    "new_to_old": [
        "{newn} {new} purane {oldn} me kya tha",
        "{newn} धारा {new} का पुराना नंबर",
        "convert {newn} {new} to the old code please",
    ],
    "subject_to_new": [
        "{subject} ka naya section {newn} me",
        "{subject} - {newn} में कौन सी धारा",
    ],
}
PLAN = {"old_to_new": 20, "new_to_old": 15, "subject_to_new": 10}  # per law -> 45 x 3 = 135


def load_rows(law):
    f, o, n, s, ao, asub = MAPS[law]
    out = []
    for r in csv.DictReader(open(DATA / f, encoding="utf-8")):
        if not r[o].strip():
            continue  # new provision, no old section
        out.append({"old": r[o].strip(), "new": r[n].strip(), "subject": r[s].strip(),
                    "ask_old": r[ao] == "1", "ask_subject": r[asub] == "1"})
    return out


def main():
    rng = random.Random(3030)
    held = set()
    for name in ("test.jsonl", "robust_messy.jsonl", "robust_messy_v2.jsonl", "test_bnss.jsonl",
                 "test_bsa.jsonl", "robust_laws.jsonl"):
        held |= {json.loads(l)["question"] for l in open(DATA / name, encoding="utf-8")}
    out = []
    for law in ("bns", "bnss", "bsa"):
        rows = load_rows(law)
        for qt, n in PLAN.items():
            ok = [r for r in rows if (qt != "old_to_new" or r["ask_old"]) and (qt != "subject_to_new" or r["ask_subject"])]
            for r in rng.sample(ok, n):
                q = rng.choice(V3[qt]).format(oldn=rng.choice(NAMES[law]["old"]), newn=rng.choice(NAMES[law]["new"]),
                                              old=r["old"], new=r["new"], subject=r["subject"].lower())
                assert q not in held, q
                out.append({"id": f"v3-{len(out):03d}", "law": law, "type": qt, "question": q,
                            "answer": r["old"] if qt == "new_to_old" else r["new"]})
    with open(DATA / "robust_v3.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(o, ensure_ascii=False) + "\n" for o in out)
    print(f"robust_v3.jsonl: {len(out)} questions")


if __name__ == "__main__":
    main()

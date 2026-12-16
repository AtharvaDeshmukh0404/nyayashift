"""Training rows and held-out tests for BNSS<->CrPC and BSA<->IEA (same design as BNS<->IPC).

Every row is a template filled from the official CAPT Bhopal tables (data/mapping_bnss.csv,
data/mapping_bsa.csv, data/*_table.csv); nothing is AI-written.

Design (as for BNS): train on ALL sections in many wordings; test one question per pair in wordings
never used in training (TEST and CASUAL_TEST below). The script refuses to write if a test question
or a test wording fragment appears in training.

Outputs:
  data/train_laws.csv            prompt, completion (BNSS + BSA rows)
  data/test_bnss.jsonl, data/test_bsa.jsonl            formal held-out tests (one per pair)
  data/robust_laws.jsonl         casual held-out questions (40 per law)
Question types: old_to_new, new_to_old, subject_to_new (answers scored by scripts/evaluate_law.py)

Usage: python scripts/build_law_data.py
"""
import csv
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

LAWS = {
    "bnss": dict(mapping="mapping_bnss.csv", table="bnss_crpc_table.csv", NEW="BNSS",
                 NEW_FULL="Bharatiya Nagarik Suraksha Sanhita, 2023", OLD="CrPC",
                 OLD_NAMES=["CrPC", "Code of Criminal Procedure", "Cr.P.C.", "CrPC 1973"],
                 OLD_FULL="Code of Criminal Procedure, 1973", NEW_HI="BNSS", topic="criminal procedure"),
    "bsa": dict(mapping="mapping_bsa.csv", table="bsa_iea_table.csv", NEW="BSA",
                NEW_FULL="Bharatiya Sakshya Adhiniyam, 2023", OLD="IEA",
                OLD_NAMES=["Indian Evidence Act", "Evidence Act", "IEA", "Indian Evidence Act 1872"],
                OLD_FULL="Indian Evidence Act, 1872", NEW_HI="BSA", topic="evidence"),
}

TRAIN = {
    "old_to_new": [
        "Under the {NEW_FULL}, which section corresponds to {OLDN} Section {old}?",
        "{OLDN} Section {old} ({subject}) has been replaced. What is the new {NEW} section?",
        "What is the {NEW} equivalent of Section {old} of the {OLDN}?",
        "{OLDN} {old} is now which {NEW} section?",
        "Which {NEW} section replaced {OLDN} Section {old}?",
        "Convert {OLDN} Section {old} to the corresponding {NEW} section.",
        "After 1 July 2024, where is {OLDN} Section {old} found in the {NEW}?",
        "Give the {NEW} section that corresponds to {OLDN} {old} ({subject}).",
    ],
    "subject_to_new": [
        "Which section of the {NEW_FULL} deals with {subject}?",
        "What is the {NEW} section for {subject}?",
        "{subject_cap}: which section of the {NEW}?",
        "In the {NEW}, the provision on {subject} is in which section?",
        "Under the {NEW}, {subject} falls under which section?",
    ],
    "new_to_old": [
        "{NEW} Section {new} corresponds to which section of the old {OLDN}?",
        "What was the {OLDN} section for what is now {NEW} Section {new}?",
        "{NEW} {new} replaced which {OLDN} section?",
        "Convert {NEW} Section {new} back to its old {OLDN} section.",
        "What is the {OLDN} equivalent of {NEW} {new}?",
    ],
}
CASUAL_TRAIN = {
    "old_to_new": ["{oldl} {old} in {newl}", "{oldl} {old} {newl} section?", "what is {oldl} {old}",
                   "{oldl} {old} ka naya section", "{oldl} sec {old} now", "tell me {newl} section for {oldl} {old}",
                   "{OLD} {old}?", "{oldl} dhara {old} {newl} mein kya hai"],
    "new_to_old": ["{newl} {new} {oldl}?", "{newl} {new} old section", "{newl} {new} pehle kya tha",
                   "which {oldl} is {newl} {new}", "{NEW} {new} ka purana {OLD} number", "{newl} {new} in old {oldl}"],
    "subject_to_new": ["{subject_l} {newl} section", "section for {subject_l} in {newl}",
                       "{subject_l} ki dhara {newl} mein", "{newl} sec for {subject_l} pls"],
    "what_is": ["what is {newl} {new}", "{newl} {new} kya hai", "explain {newl} section {new} briefly"],
}
# held-out wordings: never used for training
TEST = {
    "old_to_new": "An old case file cites {OLD} Section {old}. Which section of the {NEW} applies now?",
    "new_to_old": "Before the {NEW} came into force, which {OLD} section covered what is now {NEW} Section {new}?",
    "subject_to_new": "Today, which {NEW} section governs {subject_l}?",
}
CASUAL_TEST = {
    "old_to_new": ["quick q - {oldl} {old} under {newl} is?", "{OLD} {old} ab kis section me gaya {NEW} me",
                   "case papers mention {oldl} {old}, which {newl} section today"],
    "new_to_old": ["{newl} {new} was earlier which {oldl} section", "{NEW} sec {new} old {oldl} no.",
                   "lawyer quoted {newl} {new}, which {oldl} section is that"],
    "subject_to_new": ["{subject_l} - new {newl} section no.?", "{subject_l} ke liye nayi {newl} dhara kya hai"],
}


def ans_new(L, r):
    if r["is_new"] == "1":
        return f"{L['NEW']} Section {r['new_section']}. ({r['subject']}; a new provision with no {L['OLD']} equivalent.)"
    return f"{L['NEW']} Section {r['new_section']}. ({r['subject']}; formerly {L['OLD']} Section {r['old_section']}.)"


def ans_old(L, r):
    if r["is_new"] == "1":
        return f"None: {L['NEW']} Section {r['new_section']} ({r['subject']}) is a new provision with no {L['OLD']} equivalent."
    return f"{L['OLD']} Section {r['old_section']}. ({r['subject']}; now {L['NEW']} Section {r['new_section']}.)"


def fill(t, L, r, old_name=None):
    s = r["subject"]
    return t.format(NEW=L["NEW"], NEW_FULL=L["NEW_FULL"], OLD=L["OLD"], OLDN=old_name or L["OLD"],
                    newl=L["NEW"].lower(), oldl=L["OLD"].lower(), old=r["old_section"], new=r["new_section"],
                    subject=s.lower(), subject_cap=s, subject_l=s.lower())


def main():
    train, tests, casual = [], {}, []
    rng = random.Random(2029)
    for law, L in LAWS.items():
        rows = list(csv.DictReader(open(DATA / L["mapping"], encoding="utf-8")))
        for r in rows:
            on = lambda: rng.choice(L["OLD_NAMES"])  # noqa: E731  vary how the old law is named
            if r["ask_old"] == "1":
                train += [(fill(t, L, r, on()), ans_new(L, r)) for t in TRAIN["old_to_new"]]
                train += [(fill(t, L, r), ans_new(L, r)) for t in rng.sample(CASUAL_TRAIN["old_to_new"], 4)]
            if r["ask_subject"] == "1":
                train += [(fill(t, L, r), ans_new(L, r)) for t in TRAIN["subject_to_new"]]
                train += [(fill(t, L, r), ans_new(L, r)) for t in rng.sample(CASUAL_TRAIN["subject_to_new"], 2)]
            train += [(fill(t, L, r, on()), ans_old(L, r)) for t in TRAIN["new_to_old"]]
            train += [(fill(t, L, r), ans_old(L, r)) for t in rng.sample(CASUAL_TRAIN["new_to_old"], 3)]
            train += [(fill(t, L, r), ans_new(L, r)) for t in rng.sample(CASUAL_TRAIN["what_is"], 2)]
        # "what changed" rows straight from the official comparison summaries
        for r in csv.DictReader(open(DATA / L["table"], encoding="utf-8")):
            new = re.sub(r"\s+", "", r["new"])
            if not re.match(r"\d", new):
                continue
            head = f"{L['NEW']} Section {new} ({r['subject'].rstrip('.')}) corresponds to {L['OLD']} Section {r['old']}." \
                if r["old"].strip() not in ("-", "") and not r["old"].lower().startswith("new") else \
                f"{L['NEW']} Section {new} ({r['subject'].rstrip('.')}) is a new provision with no {L['OLD']} equivalent."
            train.append((f"How does {L['NEW']} Section {new} differ from the {L['OLD_FULL']}?", f"{head} {r['summary']}"))

        # formal held-out test: one question per pair, random eligible type
        out = []
        for r in rows:
            types = [t for t, ok in (("old_to_new", r["ask_old"] == "1"), ("new_to_old", r["is_new"] == "0"),
                                     ("subject_to_new", r["ask_subject"] == "1")) if ok]
            if not types:
                continue
            qt = rng.choice(types)
            gold = r["old_section"] if qt == "new_to_old" else r["new_section"]
            out.append({"id": f"{law}-{len(out):04d}", "law": law, "type": qt, "question": fill(TEST[qt], L, r),
                        "answer": gold, "old": r["old_section"], "new": r["new_section"], "subject": r["subject"]})
        tests[law] = out
        # casual held-out test
        for qt, n in (("old_to_new", 15), ("new_to_old", 15), ("subject_to_new", 10)):
            ok = [r for r in rows if (qt != "old_to_new" or r["ask_old"] == "1") and
                  (qt != "new_to_old" or r["is_new"] == "0") and (qt != "subject_to_new" or r["ask_subject"] == "1")]
            for r in rng.sample(ok, n):
                casual.append({"id": f"rl-{len(casual):03d}", "law": law, "type": qt,
                               "question": fill(rng.choice(CASUAL_TEST[qt]), L, r),
                               "answer": r["old_section"] if qt == "new_to_old" else r["new_section"]})

    # held-out checks
    prompts = {p for p, _ in train}
    held = {q["question"] for t in tests.values() for q in t} | {q["question"] for q in casual}
    assert not (prompts & held), f"test question in training: {next(iter(prompts & held))!r}"
    frags = {f.strip() for t in list(TEST.values()) + sum(CASUAL_TEST.values(), [])
             for f in re.split(r"\{.*?\}", t) if len(f.strip()) >= 8}
    bad = [p for p in prompts if any(f in p for f in frags)]
    assert not bad, f"training prompt shares held-out wording: {bad[0]!r}"

    random.Random(6).shuffle(train)
    with open(DATA / "train_laws.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prompt", "completion"])
        w.writerows(train)
    for law, out in tests.items():
        with open(DATA / f"test_{law}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(o, ensure_ascii=False) + "\n" for o in out)
    with open(DATA / "robust_laws.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(o, ensure_ascii=False) + "\n" for o in casual)
    from collections import Counter
    print(f"train_laws.csv: {len(train)} rows")
    for law, out in tests.items():
        print(f"test_{law}.jsonl: {len(out)} {dict(Counter(o['type'] for o in out))}")
    print(f"robust_laws.jsonl: {len(casual)}")


if __name__ == "__main__":
    main()

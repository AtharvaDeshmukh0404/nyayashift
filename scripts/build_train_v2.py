"""Run-2 training data: many phrasings per fact + short answers, all from the official table.

Why: run 1 (3-5 phrasings, sentence-long answers) taught the answer FORMAT but not the exact numbers.
Memorising facts works better when each fact is seen in many wordings and the answer is short,
so the training signal goes into the section number rather than the prose around it.

Nothing here is written by an AI: every row is a template filled from data/mapping.csv or
data/bns_ipc_table.csv (CAPT Bhopal). The held-out test wordings (build_dataset.TEST_TEMPLATES)
are never used, and the script refuses to write the file if any test question appears.

Usage: python scripts/build_train_v2.py   -> data/train_v2.csv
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
from build_dataset import TEST_TEMPLATES  # noqa: E402

IPC_TO_BNS = [
    "Under the Bharatiya Nyaya Sanhita, 2023, which section corresponds to IPC Section {ipc}?",
    "IPC Section {ipc} ({offense}) has been replaced. What is the new BNS section?",
    "What is the BNS equivalent of Section {ipc} of the Indian Penal Code?",
    "IPC {ipc} is now which BNS section?",
    "Which BNS section replaced IPC Section {ipc}?",
    "Convert IPC Section {ipc} to the corresponding BNS section.",
    "What is the new section number for IPC {ipc} under the Bharatiya Nyaya Sanhita?",
    "After the new criminal laws came into effect on 1 July 2024, where is IPC Section {ipc} found in the BNS?",
    "IPC Section {ipc} maps to which section of BNS 2023?",
    "A law student asks: what does IPC Section {ipc} become under the BNS?",
    "Give the BNS section that corresponds to IPC {ipc} ({offense}).",
]
OFFENSE_TO_BNS = [
    "Which section of the Bharatiya Nyaya Sanhita deals with {offense}?",
    "Under the new criminal law (BNS 2023), what section covers {offense}?",
    "What is the BNS section for {offense}?",
    "{offense_cap}: which section of the BNS?",
    "Name the Bharatiya Nyaya Sanhita section that covers {offense}.",
    "In BNS 2023, the provision on {offense} is in which section?",
    "Which BNS section would apply to {offense}?",
    "Under the Bharatiya Nyaya Sanhita, {offense} falls under which section?",
]
BNS_TO_IPC = [
    "BNS Section {bns} corresponds to which section of the old Indian Penal Code?",
    "What was the IPC section for what is now BNS Section {bns}?",
    "BNS {bns} replaced which IPC section?",
    "Which Indian Penal Code section is the predecessor of BNS Section {bns}?",
    "Convert BNS Section {bns} back to its old IPC section.",
    "What is the IPC equivalent of BNS {bns}?",
]


def short_bns(bns, ipc, off):
    return f"BNS Section {bns}. ({off}; formerly IPC Section {ipc}.)" if ipc else f"BNS Section {bns}. ({off}.)"


def short_ipc(bns, ipc, off):
    return f"IPC Section {ipc}. ({off}; now BNS Section {bns}.)"


def main():
    with open(DATA / "mapping.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(DATA / "bns_ipc_table.csv", encoding="utf-8") as f:
        table = list(csv.DictReader(f))
    with open(DATA / "test.jsonl", encoding="utf-8") as f:
        test_qs = {json.loads(l)["question"] for l in f if l.strip()}

    pairs = []
    for r in rows:
        ipc, bns, off = r["ipc_section"].strip(), r["bns_section"].strip(), r["offense"].strip()
        if ipc and r.get("ask_ipc", "1") != "0":
            pairs += [(t.format(ipc=ipc, offense=off), short_bns(bns, ipc, off)) for t in IPC_TO_BNS]
        if r.get("ask_offense", "1") != "0":
            o = off.lower()
            pairs += [(t.format(offense=o, offense_cap=off), short_bns(bns, ipc, off)) for t in OFFENSE_TO_BNS]
        if ipc:
            pairs += [(t.format(bns=bns), short_ipc(bns, ipc, off)) for t in BNS_TO_IPC]

    # "what changed" rows straight from the official comparison summaries (no AI rewriting)
    for r in table:
        is_new = r["ipc"].strip().lower() in ("", "-") or r["ipc"].lower().startswith("new")
        head = (f"BNS Section {r['bns']} ({r['subject'].rstrip('.')}) is a new provision with no IPC equivalent."
                if is_new else f"BNS Section {r['bns']} ({r['subject'].rstrip('.')}) corresponds to IPC Section {r['ipc']}.")
        pairs.append((f"How does BNS Section {r['bns']} differ from the old Indian Penal Code?", f"{head} {r['summary']}"))

    leaks = [p for p, _ in pairs if p in test_qs]
    if leaks:
        raise SystemExit(f"{len(leaks)} test questions found in training data, e.g. {leaks[0]!r}")
    for t in TEST_TEMPLATES.values():  # the test wording itself must not be a training template
        stem = re.sub(r"\{.*?\}", "", t)[:40]
        assert not any(stem in p for p, _ in pairs), f"test template wording leaked: {stem!r}"

    random.Random(42).shuffle(pairs)
    with open(DATA / "train_v2.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["prompt", "completion"])
        w.writerows(pairs)
    print(f"train_v2.csv: {len(pairs)} rows (0 test questions, test wordings unused)")


if __name__ == "__main__":
    main()

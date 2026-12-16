"""Turn data/mapping.csv into train.jsonl, test.jsonl and the Adaption training CSV.

Goal: teach the model the whole BNS, then check it really KNOWS it.
  - train: every mapping row, asked with the TRAIN templates below
  - test : one question per mapping row, asked with HELD-OUT templates that never appear in training
So the test measures recall of the facts under new wording, not copying of memorised sentences.
(Testing on sections never trained on would ask the model to guess facts it was never taught.)

Usage: python scripts/build_dataset.py [--seed 42]
"""
import argparse
import csv
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# Question templates. {ipc}, {bns}, {offense} are filled from the CSV.
IPC_TO_BNS = [
    "Under the Bharatiya Nyaya Sanhita, 2023, which section corresponds to IPC Section {ipc}?",
    "IPC Section {ipc} ({offense}) has been replaced. What is the new BNS section?",
    "What is the BNS equivalent of Section {ipc} of the Indian Penal Code?",
]
OFFENSE_TO_BNS = [
    "Which section of the Bharatiya Nyaya Sanhita deals with {offense}?",
    "Under the new criminal law (BNS 2023), what section covers {offense}?",
]
BNS_TO_IPC = [
    "BNS Section {bns} corresponds to which section of the old Indian Penal Code?",
]

# HELD-OUT test templates: never used for training rows.
TEST_TEMPLATES = {
    "ipc_to_bns": "An old FIR cites IPC Section {ipc}. Which section of the BNS applies to this offence now?",
    "offense_to_bns": "Today, under which BNS section would a person be charged for {offense}?",
    "bns_to_ipc": "Before the BNS came into force, which IPC section covered what is now BNS Section {bns}?",
}


def answer_text(row):
    if row["bns_section"].upper() == "REPEALED":
        return "REPEALED", f"IPC Section {row['ipc_section']} ({row['offense']}) has no equivalent in the Bharatiya Nyaya Sanhita, 2023."
    return row["bns_section"], f"BNS Section {row['bns_section']}"


def make_examples(row, n_ipc, n_off):
    """Return a list of {question, answer, answer_full, type, row_id} dicts for one mapping row."""
    out = []
    gold, full = answer_text(row)
    ipc, bns, off = row["ipc_section"].strip(), row["bns_section"].strip(), row["offense"].strip()
    meta = {"ipc": ipc, "bns": bns, "offense": off}

    if ipc and row.get("ask_ipc", "1") != "0":
        for t in IPC_TO_BNS[:n_ipc]:
            out.append({"question": t.format(ipc=ipc, offense=off), "answer": gold,
                        "answer_full": full, "type": "ipc_to_bns", **meta})
    if off and gold != "REPEALED" and row.get("ask_offense", "1") != "0":
        for t in OFFENSE_TO_BNS[:n_off]:
            out.append({"question": t.format(offense=off.lower()), "answer": gold,
                        "answer_full": full, "type": "offense_to_bns", **meta})
    if ipc and gold != "REPEALED":
        for t in BNS_TO_IPC:
            out.append({"question": t.format(bns=bns), "answer": ipc,
                        "answer_full": f"IPC Section {ipc}", "type": "bns_to_ipc", **meta})
    return out


def make_test_question(row, qtype):
    ipc, bns, off = row["ipc_section"].strip(), row["bns_section"].strip(), row["offense"].strip()
    q = TEST_TEMPLATES[qtype].format(ipc=ipc, bns=bns, offense=off.lower())
    ans = ipc if qtype == "bns_to_ipc" else bns
    return {"question": q, "answer": ans, "answer_full": f"{'IPC' if qtype == 'bns_to_ipc' else 'BNS'} Section {ans}",
            "type": qtype, "ipc": ipc, "bns": bns, "offense": off}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    with open(DATA / "mapping.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("bns_section", "").strip()]
    if not rows:
        raise SystemExit("data/mapping.csv is empty. Build it first (see data/SOURCES.md).")

    train = [ex for r in rows for ex in make_examples(r, 3, 2)]

    # one held-out question per mapping row; question type rotates so all three are covered
    rng = random.Random(args.seed)
    test = []
    for r in rows:
        types = []
        if r["ipc_section"].strip() and r.get("ask_ipc", "1") != "0":
            types.append("ipc_to_bns")
        if r.get("ask_offense", "1") != "0":
            types.append("offense_to_bns")
        if r["ipc_section"].strip():
            types.append("bns_to_ipc")
        if types:
            test.append(make_test_question(r, rng.choice(types)))

    train_qs = {ex["question"] for ex in train}
    assert not any(t["question"] in train_qs for t in test), "a test question appears in training"

    for name, examples in (("train", train), ("test", test)):
        for i, ex in enumerate(examples):
            ex["id"] = f"{name}-{i:05d}"
        with open(DATA / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for ex in examples:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        print(f"{name}: {len(examples)} questions")

    write_train_extras([], train)
    merge_verified()


def merge_verified():
    """train_final.csv = adaption_train.csv, using Adaption's verified rewrite where one exists."""
    ver = DATA / "adapted_v1_verified.csv"
    if not ver.exists():
        return
    with open(ver, encoding="utf-8") as f:
        better = {r["prompt"]: r["completion"] for r in csv.DictReader(f)}
    with open(DATA / "adaption_train.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    used = 0
    for r in rows:
        if r["prompt"] in better:
            used += better[r["prompt"]] != r["completion"]
            r["completion"] = better[r["prompt"]]
    with open(DATA / "train_final.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["prompt", "completion"])
        w.writeheader()
        w.writerows(rows)
    print(f"train_final.csv: {len(rows)} rows ({used} use Adaption's verified rewrite)  <- train on THIS")


def main_sec(s):
    m = re.match(r"\d{1,3}(?:-?[A-Z]{1,2})?", s.upper().replace(" ", ""))
    return m.group(0) if m else ""


def completion_for(ex):
    """Training target: the section first (matches the eval prompt), then one explanatory sentence."""
    ipc, bns, off = ex["ipc"], ex["bns"], ex["offense"]
    if ex["type"] == "bns_to_ipc":
        return f"IPC Section {ipc}. BNS Section {bns} ({off}) corresponds to Section {ipc} of the Indian Penal Code, 1860."
    if ex["answer"] == "REPEALED":
        return ex["answer_full"]
    return f"BNS Section {bns}. {off} is covered by Section {bns} of the Bharatiya Nyaya Sanhita, 2023" + \
        (f", which replaced IPC Section {ipc}." if ipc else ".")


def write_train_extras(test_rows, train_examples):
    """forge_input.md + adaption_train.csv, from training data and the CAPT table MINUS anything
    sharing a main section number with a test row (over-removes on purpose: no leakage)."""
    test_bns = {main_sec(r["bns_section"]) for r in test_rows}
    test_ipc = {main_sec(r["ipc_section"]) for r in test_rows if r["ipc_section"]}
    with open(DATA / "bns_ipc_table.csv", encoding="utf-8") as f:
        table = list(csv.DictReader(f))

    pairs = [(ex["question"], completion_for(ex)) for ex in train_examples]
    kept = 0
    with open(DATA / "forge_input.md", "w", encoding="utf-8") as out:
        out.write("# BNS 2023 vs IPC 1860: correspondence and comparison notes (training split)\n\n")
        for r in table:
            ipc_mains = {main_sec(t) for t in re.findall(r"\d{1,3}(?:-?[A-Z]{1,2})?", r["ipc"].upper().replace(" ", ""))}
            if main_sec(r["bns"]) in test_bns or ipc_mains & test_ipc:
                continue
            is_new = r["ipc"].strip().lower() in ("", "-") or r["ipc"].lower().startswith("new")
            ipc = "None (new in BNS)" if is_new else r["ipc"]
            out.write(f"## BNS Section {r['bns']}: {r['subject']}\n- Corresponding IPC section: {ipc}\n"
                      f"- What changed: {r['summary']}\n\n")
            head = (f"BNS Section {r['bns']} ({r['subject'].rstrip('.')}) is a new provision with no IPC equivalent."
                    if is_new else
                    f"BNS Section {r['bns']} ({r['subject'].rstrip('.')}) corresponds to IPC Section {r['ipc']}.")
            pairs.append((f"How does BNS Section {r['bns']} differ from the old Indian Penal Code?",
                          f"{head} {r['summary']}"))
            kept += 1

    with open(DATA / "adaption_train.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["prompt", "completion"])
        w.writerows(pairs)
    print(f"forge_input.md: {kept} of {len(table)} table rows")
    print(f"adaption_train.csv: {len(pairs)} prompt/completion rows")


if __name__ == "__main__":
    main()

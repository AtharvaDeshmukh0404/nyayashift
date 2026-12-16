"""Run 5 training data = train_v3.csv (run 4: legal templates + general replay) + casual phrasings.

What's new, all filled from the official table (data/mapping.csv), nothing AI-written:
  * casual / short / lowercase / Hinglish / Hindi question forms ("ipc 406 in bns", "what is ipc 406",
    "bns 316 pehle kya tha", "dowry death ki dhara bns mein"), 4 random forms per fact and direction;
  * bare BNS numbers ("bns 316" instead of "316(2)"): the answer lists every part of that section and
    the IPC section each came from, because most BNS sections merged several IPC sections.

Held-out checks (the script refuses to write if any fail):
  * no question from test.jsonl, robust_messy.jsonl, robust_messy_v2.jsonl, general_qs/general_eval;
  * no training prompt contains any literal wording fragment of the robust_messy_v2 templates.

Output: data/train_run5.csv (prompt, completion)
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
from build_robust_v2 import V2, bare_groups  # noqa: E402
from build_train_v2 import short_bns, short_ipc  # noqa: E402

IPC_CASUAL = [
    "ipc {ipc} in bns", "ipc {ipc} bns section?", "what is ipc {ipc}", "ipc {ipc} ka naya section",
    "IPC dhara {ipc} BNS mein kya hai", "tell me bns section for ipc {ipc}", "IPC {ipc}?",
    "ipc sec. {ipc} now", "IPC {ipc} new law", "IPC धारा {ipc} नया BNS सेक्शन",
]
BNS_CASUAL = [
    "bns {bns} ipc?", "bns {bns} old section", "bns {bns} pehle kya tha", "which ipc is bns {bns}",
    "BNS {bns} ka purana IPC number", "bns {bns} in old ipc", "BNS धारा {bns} पुराना IPC",
]
WHAT_IS_BNS = ["what is bns {bns}", "bns {bns} kya hai", "explain bns section {bns} briefly"]
OFF_CASUAL = [
    "{offense} bns section", "section for {offense} in new law", "{offense} ki dhara bns mein",
    "what section is {offense} now", "bns sec for {offense} pls", "{offense}?? which section",
]
BARE = BNS_CASUAL[:4] + ["BNS {bns} replaced which IPC section?", "What is the IPC equivalent of BNS {bns}?"]


def bare_answer(main, parts):
    ipcs = {i for _, i, _ in parts}
    if len(ipcs) == 1:  # one source section: answer like any BNS->IPC question
        b, i, o = parts[0]
        return short_ipc(b, i, o)
    body = "; ".join(f"{b} = IPC {i} ({o})" for b, i, o in parts)
    return f"BNS Section {main} has several parts, from different IPC sections: {body}."


def main():
    rows = list(csv.DictReader(open(DATA / "mapping.csv", encoding="utf-8")))
    base = [(r["prompt"], r["completion"]) for r in csv.DictReader(open(DATA / "train_v3.csv", encoding="utf-8"))]
    rng = random.Random(5)

    new = []
    for r in rows:
        ipc, bns, off = r["ipc_section"].strip(), r["bns_section"].strip(), r["offense"].strip()
        if ipc and r["ask_ipc"] == "1":
            new += [(t.format(ipc=ipc), short_bns(bns, ipc, off)) for t in rng.sample(IPC_CASUAL, 4)]
        if ipc:
            new += [(t.format(bns=bns), short_ipc(bns, ipc, off)) for t in rng.sample(BNS_CASUAL, 4)]
        new += [(t.format(bns=bns), short_bns(bns, ipc, off)) for t in rng.sample(WHAT_IS_BNS, 2)]
        if r["ask_offense"] == "1":
            new += [(t.format(offense=off.lower()), short_bns(bns, ipc, off)) for t in rng.sample(OFF_CASUAL, 4)]
    for m, parts in bare_groups(rows).items():
        new += [(t.format(bns=m), bare_answer(m, parts)) for t in BARE]

    # held-out checks
    held = set()
    for name in ("test.jsonl", "robust_messy.jsonl", "robust_messy_v2.jsonl", "general_qs.jsonl", "general_eval.jsonl"):
        held |= {json.loads(l)["question"] for l in open(DATA / name, encoding="utf-8")}
    before = len(new)
    new = [(p, c) for p, c in new if p not in held]  # e.g. an old-messy question that happens to coincide
    frags = {f.strip() for t in sum(V2.values(), []) for f in re.split(r"\{.*?\}", t) if len(f.strip()) >= 8}
    bad = [p for p, _ in new if any(f in p for f in frags)]
    assert not bad, f"training prompt shares wording with the fresh test set: {bad[0]!r}"
    assert not ({p for p, _ in base} & held)

    rows_out = base + new
    random.Random(55).shuffle(rows_out)
    with open(DATA / "train_run5.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prompt", "completion"])
        w.writerows(rows_out)
    print(f"run-4 data {len(base)} + new casual/bare {len(new)} (dropped {before - len(new)} held-out collisions) "
          f"= {len(rows_out)} rows -> data/train_run5.csv")


if __name__ == "__main__":
    main()

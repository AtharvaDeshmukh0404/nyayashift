"""Fresh messy-question test set for run 5 (data/robust_messy_v2.jsonl, 105 questions).

Why a new set: run 5 adds casual phrasings to training after we had looked at the misses on
data/robust_messy.jsonl, so that set is no longer a clean test for run 5. These templates were
written BEFORE the run-5 training templates, use different wording from both, and
build_train_run5.py refuses to write training data that shares any of their wording.

Also covers the "bare BNS number" case ("bns 103" for 103(1)), only where the official table maps
that main section to a single IPC section, so the gold answer is unambiguous.

Usage: python scripts/build_robust_v2.py
"""
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

V2 = {
    "ipc_to_bns": [
        "quick q - ipc {ipc} under bns is?",
        "IPC {ipc} ab kis section me gaya BNS me",
        "in the new sanhita where did ipc {ipc} go",
        "Sec. {ipc} IPC - corresponding BNS provision?",
        "case was filed under ipc {ipc} in 2019, which bns section today",
        "आईपीसी धारा {ipc} बीएनएस में कौन सी है",
    ],
    "bns_to_ipc": [
        "bns {bns} was earlier which ipc section",
        "BNS sec {bns} old ipc no.",
        "पुराने आईपीसी में बीएनएस {bns} कौन सा सेक्शन था",
        "what did they call bns {bns} in the indian penal code",
        "chargesheet says bns {bns}, which ipc section is that",
    ],
    "offense_to_bns": [
        "what's the new law section if someone commits {offense}",
        "{offense} - new bns section no.?",
        "{offense} ke liye nayi dhara kya hai",
        "police complaint for {offense}, which bns section applies",
    ],
}


def bare_groups(rows, max_parts=9):
    """Main BNS section -> [(bns subsection, ipc, offence)] for sections that have subsections.
    Asked about the bare number ("bns 316"), the right answer lists every part. Very long definition
    sections (e.g. BNS 2 with 30+ parts) are left out."""
    g = defaultdict(list)
    for r in rows:
        if r["ipc_section"].strip():
            g[r["bns_section"].split("(")[0]].append((r["bns_section"], r["ipc_section"], r["offense"]))
    return {m: v for m, v in g.items() if any("(" in b for b, _, _ in v) and len(v) <= max_parts}


def main():
    rows = list(csv.DictReader(open(DATA / "mapping.csv", encoding="utf-8")))
    held = set()
    for name in ("test.jsonl", "robust_messy.jsonl"):
        held |= {json.loads(l)["question"] for l in open(DATA / name, encoding="utf-8")}
    for name in ("train_v2.csv", "train_v3.csv"):
        held |= {r["prompt"] for r in csv.DictReader(open(DATA / name, encoding="utf-8"))}
    groups = bare_groups(rows)
    rng = random.Random(2028)

    out = []
    for qtype in ("ipc_to_bns", "bns_to_ipc", "offense_to_bns"):
        ok = [r for r in rows if r["ipc_section"].strip()
              and (qtype != "ipc_to_bns" or r["ask_ipc"] == "1")
              and (qtype != "offense_to_bns" or r["ask_offense"] == "1")]
        for r in rng.sample(ok, 30):
            q = rng.choice(V2[qtype]).format(ipc=r["ipc_section"], bns=r["bns_section"], offense=r["offense"].lower())
            assert q not in held, q
            out.append({"id": f"m2-{len(out):03d}", "question": q, "type": qtype, "form": "full",
                        "answer": r["ipc_section"] if qtype == "bns_to_ipc" else r["bns_section"],
                        "ipc": r["ipc_section"], "bns": r["bns_section"], "offense": r["offense"]})
    # 15 extra BNS->IPC questions with the bare main number; gold = every IPC section it absorbed
    for m in rng.sample(sorted(groups), 15):
        q = rng.choice(V2["bns_to_ipc"]).format(bns=m)
        assert q not in held, q
        out.append({"id": f"m2-{len(out):03d}", "question": q, "type": "bns_bare", "form": "bare",
                    "answer": "|".join(sorted({i for _, i, _ in groups[m]})), "bns": m})
    with open(DATA / "robust_messy_v2.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(o, ensure_ascii=False) + "\n" for o in out)
    print(f"robust_messy_v2.jsonl: {len(out)} questions ({sum(o["form"] == "bare" for o in out)} with a bare BNS number)")


if __name__ == "__main__":
    main()

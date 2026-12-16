"""Score the robustness checks.

Usage: python scripts/score_robustness.py messy   results/messy_base.jsonl results/messy_run3.jsonl
       python scripts/score_robustness.py messy2  results/messy2_run4.jsonl ...   (fresh set, data/robust_messy_v2.jsonl)
       python scripts/score_robustness.py general results/general_base.jsonl results/general_run3.jsonl

messy2 "bns_bare" questions ("bns 316" without the subsection): strict = the answer cites exactly the
IPC sections that BNS section absorbed (all of them, no others); lenient = at least one, and no wrong ones.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import SECTION_RE, extract, main_section, norm  # noqa: E402


def load(path):
    return {json.loads(l)["id"]: json.loads(l) for l in open(path, encoding="utf-8") if l.strip()}


def cited_ipc(ans):
    law = r"(?:IPC|Indian\s+Penal\s+Code)"
    pats = [rf"{law}(?:'s)?\s*(?:section|sec\.?|s\.)?\s*{SECTION_RE.pattern}",      # IPC Section 302
            rf"section\s+{SECTION_RE.pattern}\s+of\s+(?:the\s+)?{law}"]             # Section 302 of the IPC
    return {main_section(norm(m.group(1) + m.group(2)))
            for p in pats for m in re.finditer(p, ans, re.I)}


def messy(paths, gold_file="robust_messy.jsonl"):
    gold = load(ROOT / "data" / gold_file)
    for p in paths:
        preds = load(p)
        st = defaultdict(lambda: [0, 0, 0])
        for gid, g in gold.items():
            ans = preds.get(gid, {}).get("prediction", "")
            if g["type"] == "bns_bare":
                want_set = {main_section(norm(x)) for x in g["answer"].split("|")}
                got_set = cited_ipc(ans)
                s_ok, l_ok = got_set == want_set, bool(got_set) and got_set <= want_set
            else:
                got, want = extract(ans, g["type"]), norm(g["answer"])
                s_ok, l_ok = got == want, got != "" and main_section(got) == main_section(want)
            for k in (g["type"], "overall"):
                st[k][0] += 1
                st[k][1] += s_ok
                st[k][2] += l_ok
        print(f"\n== {Path(p).name}")
        for k in sorted(st, key=lambda k: k == "overall"):
            n, s, l = st[k]
            print(f"  {k:<16}{n:>4}  strict {s / n:6.1%}  lenient {l / n:6.1%}")


def general(paths):
    gold = load(ROOT / "data" / "general_qs.jsonl")
    for p in paths:
        preds = load(p)
        ok = legal = 0
        print(f"\n== {Path(p).name}")
        for gid, g in gold.items():
            ans = preds.get(gid, {}).get("prediction", "")
            hit = any(k.lower() in ans.lower() for k in g["keywords"])
            leak = bool(re.search(r"\b(BNS|IPC|Bharatiya Nyaya|Penal Code)\b", ans, re.I))
            ok += hit
            legal += leak
            print(f"  {'OK ' if hit else 'BAD'}{' [LEGAL!]' if leak else ''} {g['question'][:45]:<46} -> {ans[:70]!r}")
        print(f"  correct {ok}/{len(gold)} | answers that mention BNS/IPC unprompted: {legal}/{len(gold)}")


if __name__ == "__main__":
    {"messy": messy, "general": general,
     "messy2": lambda ps: messy(ps, "robust_messy_v2.jsonl")}[sys.argv[1]](sys.argv[2:])

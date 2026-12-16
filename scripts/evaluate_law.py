"""Score BNSS<->CrPC and BSA<->IEA answers, same rules as scripts/evaluate.py (strict = exact
subsection, lenient = main section), with the law names swapped in.

Usage: python scripts/evaluate_law.py data/test_bnss.jsonl results/bnss_run6.jsonl [more prediction files]
       python scripts/evaluate_law.py data/robust_laws.jsonl results/rlaws_run6.jsonl
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import extract, main_section, norm  # noqa: E402

NAMES = {
    "bns": {"new": r"(?:BNS(?!S)|Bharatiya\s+Nyaya\s+Sanhita)",
            "old": r"(?:IPC|Indian\s+Penal\s+Code)"},
    "bnss": {"new": r"(?:BNSS|Bharatiya\s+Nagarik\s+Suraksha\s+Sanhita)",
             "old": r"(?:Cr\.?\s?P\.?\s?C\.?|Code\s+of\s+Criminal\s+Procedure)"},
    "bsa": {"new": r"(?:BSA|Bharatiya\s+Sakshya\s+Adhiniyam)",
            "old": r"(?:IEA|(?:Indian\s+)?Evidence\s+Act)"},
}


def first_law(ans):
    """(law, side) of the first law the answer names, e.g. ('bsa', 'new') for 'BSA Section 328...'."""
    best = None
    for law, sides in NAMES.items():
        for side, pat in sides.items():
            m = re.search(pat, ans, re.I)
            if m and (best is None or m.start() < best[0]):
                best = (m.start(), law, side)
    return best[1:] if best else None


def score(gold_path, pred_path):
    gold = [json.loads(l) for l in open(gold_path, encoding="utf-8") if l.strip()]
    preds = {json.loads(l)["id"]: json.loads(l)["prediction"] for l in open(pred_path, encoding="utf-8") if l.strip()}
    st = defaultdict(lambda: [0, 0, 0])
    for g in gold:
        side = "old" if g["type"] == "new_to_old" else "new"
        ans = preds.get(g["id"], "")
        got = extract(ans, g["type"], target=NAMES[g["law"]][side])
        named = first_law(ans)
        if named and named != (g["law"], side):
            got = "WRONG_LAW"  # answered with a different law than asked, whatever the number
        want = norm(g["answer"])
        for k in (f"{g['law']}:{g['type']}", f"{g['law']}:overall", "overall"):
            st[k][0] += 1
            st[k][1] += got == want
            st[k][2] += got != "" and main_section(got) == main_section(want)
    print(f"\n== {Path(pred_path).name}  (gold: {Path(gold_path).name})")
    print(f"{'type':<26}{'n':>5}  strict  lenient")
    for k in sorted(st, key=lambda k: (k == "overall", k.endswith("overall"), k)):
        n, s, l = st[k]
        print(f"{k:<26}{n:>5}  {s / n:6.1%}  {l / n:6.1%}")


if __name__ == "__main__":
    for p in sys.argv[2:]:
        score(sys.argv[1], p)

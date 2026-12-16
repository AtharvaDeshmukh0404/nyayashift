"""Score one or more prediction files against data/test.jsonl.

A prediction file is JSONL with {"id": ..., "prediction": "<raw model output>"} per line.
(run_hf.py writes this format; for models you can only query in a UI, fill it by hand or by script.)

Metrics:
  strict  - the section incl. subsection matches exactly, e.g. 318(4) == 318(4)
  lenient - the main section number matches, e.g. 318 == 318(4)
Both are reported per question type, plus overall.

Usage: python scripts/evaluate.py results/base.jsonl results/finetuned.jsonl
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SECTION_RE = re.compile(r"\b(\d{1,3}(?:-?[A-Z]{1,2}\b)?)\s*((?:\(\s*[0-9a-z]+\s*\))*)", re.I)  # 420, 304B, 171-I


def norm(s):
    return re.sub(r"\s+", "", s).upper()


def extract(pred, qtype, target=None):
    """Pull the section the model answered with: the first section number after the word BNS/IPC if present,
    else the first section-like number in the text. `target` overrides the law-name pattern (used by
    scripts/evaluate_law.py for BNSS/CrPC/BSA/IEA)."""
    text = pred.strip()
    if re.search(r"\b(repealed|no equivalent|omitted|dropped|not retained)\b", text, re.I):
        return "REPEALED"
    if target is None:
        target = (r"(?:IPC|Indian\s+Penal\s+Code)" if qtype == "bns_to_ipc"
                  else r"(?:BNS(?!S)|Bharatiya\s+Nyaya\s+Sanhita)")  # BNS, but not BNSS
    sec = SECTION_RE.pattern
    # 1) "Section X of the <target law>"   2) "<target law> Section X"   3) first "Section X"   4) first number
    m = (re.search(rf"section\s+{sec}\s+of\s+(?:the\s+)?(?:new\s+|old\s+)?{target}", text, re.I)
         or re.search(rf"{target}[^0-9]{{0,25}}{sec}", text, re.I)
         or re.search(rf"section[^0-9]{{0,5}}{sec}", text, re.I)
         or SECTION_RE.search(text))
    if not m:
        return ""
    return norm(m.group(1) + m.group(2))


def main_section(s):
    return re.sub(r"\(.*", "", s)


def score(pred_path, gold):
    preds = {}
    with open(pred_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                p = json.loads(line)
                preds[p["id"]] = p["prediction"]

    stats = defaultdict(lambda: [0, 0, 0])  # type -> [n, strict, lenient]
    for ex in gold:
        got = extract(preds.get(ex["id"], ""), ex["type"])
        want = norm(ex["answer"])
        for key in (ex["type"], "overall"):
            s = stats[key]
            s[0] += 1
            s[1] += got == want
            s[2] += main_section(got) == main_section(want) and got != ""
    missing = sum(1 for ex in gold if ex["id"] not in preds)
    return stats, missing


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    with open(ROOT / "data" / "test.jsonl", encoding="utf-8") as f:
        gold = [json.loads(l) for l in f if l.strip()]

    for path in sys.argv[1:]:
        stats, missing = score(path, gold)
        print(f"\n== {path}" + (f"  (WARNING: {missing} test ids missing)" if missing else ""))
        print(f"{'type':<16}{'n':>5}{'strict':>10}{'lenient':>10}")
        for key in sorted(stats, key=lambda k: k == "overall"):
            n, st, le = stats[key]
            print(f"{key:<16}{n:>5}{st / n:>10.1%}{le / n:>10.1%}")


if __name__ == "__main__":
    main()

"""Check an Adaption-adapted dataset against our original, verified rows.

For every row, compares `enhanced_completion` with the original `prompt` + `completion` (which come
straight from the official CAPT table) and sorts it into:
  WRONG_SECTION  - mentions a section number that is not in the original row  (hallucinated mapping)
  MISSING_ANSWER - drops the section number that the original answer starts with
  NEW_FACTS      - section numbers OK, but adds amounts / durations not in the original (unverifiable)
  OK             - everything it states is backed by the original row

Writes data/<name>_verified.csv with prompt, completion = enhanced if OK, else the original completion.

Usage: python scripts/verify_adapted.py data/adapted_v1.csv
"""
import csv
import re
import sys
from collections import Counter
from pathlib import Path

csv.field_size_limit(10**9)
SEC = r"\d{1,3}(?:-?[A-Z]{1,2})?(?:\s*\(\s*\d+\s*\))*"
# a section reference: "Section 318(4)", "Sections 302 and 304", "IPC 420", "BNS 103(1)", "S. 64"
REF = re.compile(rf"(?:sections?|ipc|bns|s\.)\s*({SEC}(?:\s*(?:,|and|or|to|/)\s*{SEC})*)", re.I)
# numbers that state facts we can't verify from the row: money, years/months/days
FACT = re.compile(r"(?:₹|rs\.?|rupees)\s*[\d,]+|[\d,]+\s*(?:rupees|lakh|crore)|\b(?:\d+|one|two|three|four|five|six|seven|"
                  r"eight|nine|ten|fourteen|twenty)\s+(?:years?|months?|days?)\b", re.I)


def norm(s):
    return re.sub(r"\s+", "", s).upper()


def sections(text):
    out = set()
    for m in REF.finditer(text):
        for s in re.findall(SEC, m.group(1)):
            out.add(norm(s))
    return out


def facts(text):
    return {norm(f) for f in FACT.findall(text)}


def classify(row):
    orig = row["prompt"] + " " + row["completion"]
    enh = row.get("enhanced_completion") or ""
    if not enh.strip():
        return "EMPTY"
    allowed = sections(orig)
    allowed_main = {re.sub(r"\(.*", "", s) for s in allowed}
    for s in sections(enh):
        if s not in allowed and s not in allowed_main:
            return "WRONG_SECTION"
    m = re.match(rf"(?:BNS|IPC) Section ({SEC})", row["completion"])
    if m and norm(m.group(1)) not in sections(enh):
        return "MISSING_ANSWER"
    if facts(enh) - facts(orig):
        return "NEW_FACTS"
    return "OK"


def main():
    src = Path(sys.argv[1])
    with open(src, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    labels = [classify(r) for r in rows]
    counts = Counter(labels)
    print(f"{len(rows)} rows in {src.name}")
    for k in ("OK", "NEW_FACTS", "MISSING_ANSWER", "WRONG_SECTION", "EMPTY"):
        print(f"  {k:<15}{counts.get(k, 0):>6}  ({counts.get(k, 0) / len(rows):.1%})")

    shown = Counter()
    for r, lab in zip(rows, labels):
        if lab in ("WRONG_SECTION", "MISSING_ANSWER", "NEW_FACTS") and shown[lab] < 3:
            shown[lab] += 1
            print(f"\n[{lab}] {r['prompt'][:100]}\n  original: {r['completion'][:160]}\n  adapted : {r['enhanced_completion'][:260]}")

    out = src.with_name(src.stem + "_verified.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["prompt", "completion"])
        for r, lab in zip(rows, labels):
            w.writerow([r["prompt"], r["enhanced_completion"] if lab == "OK" else r["completion"]])
    print(f"\n-> {out}: adapted text kept for {counts.get('OK', 0)} rows, original kept for the rest")


if __name__ == "__main__":
    main()

"""Extract the CAPT Bhopal BNS↔IPC correspondence table into data/bns_ipc_table.csv.

Source: data/raw/capt_bns_ipc_comparison.pdf
Output columns: bns, subject, ipc, summary, page
Rows split across a page break (empty BNS cell) are merged into the previous row.

Usage: python scripts/extract_pdf.py
"""
import csv
import re
from pathlib import Path

import pdfplumber

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT / "data" / "raw" / "capt_bns_ipc_comparison.pdf"
OUT = ROOT / "data" / "bns_ipc_table.csv"

BNS_RE = re.compile(r"^\d{1,3}\s*(\(\s*[0-9a-z]+\s*\))*$", re.I)


def clean(s):
    if s is None:
        return ""
    s = s.replace("�", "'").replace("‘", "'").replace("’", "'")
    s = s.replace("“", '"').replace("”", '"')
    s = re.sub(r"-\n", "-", s)
    s = re.sub(r"\s*\n\s*", " ", s)
    return re.sub(r"\s{2,}", " ", s).strip()


def main():
    rows = []
    with pdfplumber.open(PDF) as pdf:
        for pno, page in enumerate(pdf.pages, 1):
            for table in page.extract_tables():
                for raw in table:
                    cells = [clean(c) for c in raw if c is not None]
                    if len(cells) < 4:
                        continue  # header fragments / page junk
                    bns, subject, ipc, summary = cells[0], cells[1], cells[2], " ".join(cells[3:])
                    if bns.lower().startswith("bns") or subject.lower() in ("subject", "bns"):
                        continue  # header row
                    bns = re.sub(r"\s+", "", bns)
                    if not bns and rows:  # continuation of previous row across page break
                        prev = rows[-1]
                        prev["subject"] = (prev["subject"] + " " + subject).strip()
                        prev["ipc"] = (prev["ipc"] + " " + ipc).strip()
                        prev["summary"] = (prev["summary"] + " " + summary).strip()
                        continue
                    rows.append({"bns": bns, "subject": subject, "ipc": ipc, "summary": summary, "page": pno})

    bad = [r for r in rows if not BNS_RE.match(r["bns"])]
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["bns", "subject", "ipc", "summary", "page"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {OUT.relative_to(ROOT)}")
    if bad:
        print(f"{len(bad)} rows with an unusual BNS cell (check by hand):")
        for r in bad:
            print(f"  p{r['page']}: {r['bns']!r} | {r['subject'][:50]!r} | ipc={r['ipc']!r}")


if __name__ == "__main__":
    main()

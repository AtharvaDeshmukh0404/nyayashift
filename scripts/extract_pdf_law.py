"""Extract the CAPT Bhopal correspondence tables for the other two 2024 criminal laws.

Same author and format as the BNS<->IPC table (scripts/extract_pdf.py); only the column order differs.
Sources (copies hosted by Kerala Prisons; the BNS copy there is byte-identical to ours):
  https://keralaprisons.gov.in/userfiles/act-and-rules/comparison_summary_BNSS_to_CrPC.pdf
  https://keralaprisons.gov.in/userfiles/act-and-rules/comparison_summary_BSA_to_IEA.pdf
saved in data/raw/new/.

Output columns: new, subject, old, summary, page
  bnss: data/bnss_crpc_table.csv   (new = BNSS section, old = CrPC section)
  bsa:  data/bsa_iea_table.csv     (new = BSA section,  old = IEA section)

Usage: python scripts/extract_pdf_law.py bnss|bsa
"""
import csv
import re
import sys
from pathlib import Path

import pdfplumber

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from extract_pdf import clean  # noqa: E402

LAWS = {
    # pdf, output, column order (indexes of new, subject, old, summary), header words
    "bnss": ("comparison_summary_BNSS_to_CrPC.pdf", "bnss_crpc_table.csv", (0, 1, 2, 3), ("bnss", "subject")),
    "bsa": ("comparison_summary_BSA_to_IEA.pdf", "bsa_iea_table.csv", (0, 2, 1, 3), ("bsa", "subject")),
}
NEW_RE = re.compile(r"^\d{1,3}[A-Z]?\s*(\(\s*[0-9a-z]+\s*\))*$", re.I)


def main(law):
    pdf_name, out_name, (i_new, i_sub, i_old, i_sum), heads = LAWS[law]
    rows = []
    with pdfplumber.open(ROOT / "data" / "raw" / "new" / pdf_name) as pdf:
        for pno, page in enumerate(pdf.pages, 1):
            # pages after the first have no top border on the table, so pdfplumber drops their
            # first row; an explicit line just above the first word restores it
            words = page.extract_words()
            top = min(w["top"] for w in words) - 2 if words else 0
            for table in page.extract_tables({"explicit_horizontal_lines": [top]}):
                for raw in table:
                    cells = [clean(c) for c in raw if c is not None]
                    if len(cells) < 4:
                        continue
                    new, subject, old = cells[i_new], cells[i_sub], cells[i_old]
                    summary = " ".join(cells[3:]) if i_sum == 3 else cells[i_sum]
                    if any(new.lower().startswith(h) for h in heads) or subject.lower() == "subject":
                        continue  # header row
                    new = re.sub(r"\s+", "", new)
                    if not new and rows:  # row continued across a page break
                        prev = rows[-1]
                        prev["subject"] = (prev["subject"] + " " + subject).strip()
                        prev["old"] = (prev["old"] + " " + old).strip()
                        prev["summary"] = (prev["summary"] + " " + summary).strip()
                        continue
                    rows.append({"new": new, "subject": subject, "old": old, "summary": summary, "page": pno})

    # rows pdfplumber cannot see as table cells (no ruling line), copied from the page text by hand
    MANUAL = {"bsa": [{"new": "125", "subject": "Witness unable to communicate verbally.", "old": "119",
                       "summary": "No change.", "page": 10}]}
    for m in MANUAL.get(law, []):
        if not any(r["new"] == m["new"] for r in rows):
            rows.append(m)
    rows.sort(key=lambda r: (r["page"], int(re.match(r"\d+", r["new"]).group()) if re.match(r"\d+", r["new"]) else 0))

    out = ROOT / "data" / out_name
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["new", "subject", "old", "summary", "page"])
        w.writeheader()
        w.writerows(rows)
    bad = [r for r in rows if not NEW_RE.match(r["new"])]
    print(f"{law}: {len(rows)} rows -> {out.relative_to(ROOT)}; {len(bad)} with an unusual section cell")
    for r in bad[:40]:
        print(f"  p{r['page']}: {r['new']!r} | {r['subject'][:40]!r} | old={r['old'][:30]!r}")


if __name__ == "__main__":
    main(sys.argv[1])

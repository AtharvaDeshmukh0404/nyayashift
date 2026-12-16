"""Build benchmark pairs for BNSS<->CrPC and BSA<->IEA, like make_mapping.py does for BNS<->IPC.

Input:  data/bnss_crpc_table.csv, data/bsa_iea_table.csv   (from scripts/extract_pdf_law.py)
Output: data/mapping_bnss.csv, data/mapping_bsa.csv
        columns: old_section, new_section, subject, ask_old, ask_subject, is_new
  is_new=1      the table marks the provision as new (old cell "-" / "New"): no old equivalent.
  ask_old=0     that old section maps to more than one new entry -> don't ask "old X -> new ?"
  ask_subject=0 subject is a definition / not unique -> don't ask "subject -> new ?"
Rows with an old cell that lists several different sections ("41 & 41A") are left out.

Usage: python scripts/make_mapping_law.py
"""
import csv
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUB = r"(?:\([0-9a-z]{1,3}\))"


def norm_old(s):
    """'154' -> '154'; '2(r )' -> '2(r)'; '2(a)]' -> '2(a)'; '3, para 1' -> '3'; '-'/'New' -> 'NEW';
    several different sections ('41 & 41A') -> None."""
    s = re.sub(r"\s+", "", s).rstrip(",.]").replace("[", "")
    if s in ("-", "") or s.lower().startswith("new"):
        return "NEW"
    s = re.sub(r",para\d+$", "", s, flags=re.I)
    s = re.sub(r"^IEA", "", s, flags=re.I)
    m = re.fullmatch(rf"(\d{{1,3}}(?:-?[A-Z]{{1,2}})?{SUB}*)", s, re.I)
    if m:
        return m.group(1).upper() if not re.search(r"\([a-z]", m.group(1)) else \
            re.sub(r"^(\d+[A-Z]*)", lambda x: x.group(1).upper(), m.group(1))
    return None


def norm_new(s):
    """'173' / '2(1)(a)' / '132(1)&(2)' -> first form; 'Firstprovisotosection22' -> '22' (a proviso
    of section 22); anything else -> None."""
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"^(?:first|second)?provisotosection", "", s, flags=re.I)
    m = re.fullmatch(rf"(\d{{1,3}}[A-Z]?{SUB}*)(?:[&/,]{SUB})*", s)
    return m.group(1) if m else None


def build(law, table_file, out_file):
    table = list(csv.DictReader(open(ROOT / "data" / table_file, encoding="utf-8")))
    pairs, skipped = [], 0
    for r in table:
        new = norm_new(r["new"])
        # "41 & 41A" -> one pair per old section (both now live in the same new section)
        olds = [norm_old(x) for x in re.split(r"\s*&\s*", r["old"])]
        if not new or not all(olds):
            skipped += 1
            continue
        for old in olds:
            pairs.append({"old_section": "" if old == "NEW" else old, "new_section": new,
                          "subject": r["subject"].rstrip(". ").strip(), "is_new": int(old == "NEW")})
    old_count = Counter(p["old_section"] for p in pairs if p["old_section"])
    sub_count = Counter(p["subject"].lower() for p in pairs)
    for p in pairs:
        p["ask_old"] = int(bool(p["old_section"]) and old_count[p["old_section"]] == 1)
        bad = (p["new_section"].startswith("2(") or "ditto" in p["subject"].lower()
               or len(p["subject"]) < 8 or sub_count[p["subject"].lower()] > 1)
        p["ask_subject"] = int(not bad)
    with open(ROOT / "data" / out_file, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["old_section", "new_section", "subject", "ask_old", "ask_subject", "is_new"])
        w.writeheader()
        w.writerows(pairs)
    print(f"{law}: {len(pairs)} pairs of {len(table)} rows ({skipped} skipped), new provisions {sum(p['is_new'] for p in pairs)}, "
          f"askable old->new {sum(p['ask_old'] for p in pairs)}, subject->new {sum(p['ask_subject'] for p in pairs)} -> data/{out_file}")


if __name__ == "__main__":
    build("bnss", "bnss_crpc_table.csv", "mapping_bnss.csv")
    build("bsa", "bsa_iea_table.csv", "mapping_bsa.csv")

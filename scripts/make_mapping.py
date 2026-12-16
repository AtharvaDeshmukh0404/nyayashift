"""Build data/mapping.csv (benchmark pairs) from data/bns_ipc_table.csv.

Keeps only rows whose IPC cell is a single clean section (e.g. "420", "304B", "171-I"),
so every question has one unambiguous gold answer. Rows marked New / "-" / multi-section
are not benchmark questions, but they still go into the Forge training notes.

Flags:
  ask_ipc=0      the IPC section maps to more than one BNS entry -> don't ask "IPC X -> BNS ?"
  ask_offense=0  subject is a definition, "Ditto", or not unique -> don't ask "offense -> BNS ?"

Usage: python scripts/make_mapping.py
"""
import csv
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def norm_ipc(s):
    """'420' -> '420'; '376(3)' -> '376(3)'; '376(1) & 376(2)' / '228A (1)/(2)' -> '376' / '228A'.
    Anything else (ranges, lists of different sections, 'Explanation' rows) -> None."""
    if "explan" in s.lower():
        return None
    s = re.sub(r"\s+", "", s).rstrip(",.").upper()
    if re.fullmatch(r"\d{1,3}(-?[A-Z]{1,2})?(\(\d+\))?", s):
        return s
    mains = re.findall(r"\d{1,3}(?:-?[A-Z]{1,2})?(?=\()", s)
    leftover = re.sub(r"\d{1,3}(-?[A-Z]{1,2})?|\(\d+\)|[&/,]|AND", "", s)
    if mains and len(set(mains)) == 1 and not leftover:
        return mains[0]
    return None


def norm_bns(s):
    """'318(4)' -> '318(4)'; '351(2)/(3)' or '309(1),(2),(3)' -> first subsection, e.g. '351(2)'."""
    m = re.fullmatch(r"(\d{1,3}(?:\(\d+\))?)((?:[/,]\(\d+\))*)", s)
    return m.group(1) if m else None


def main():
    with open(ROOT / "data" / "bns_ipc_table.csv", encoding="utf-8") as f:
        table = list(csv.DictReader(f))

    pairs = []
    for r in table:
        ipc = norm_ipc(r["ipc"])
        bns = norm_bns(r["bns"])
        if not ipc or not bns:
            continue
        offense = r["subject"].rstrip(". ")
        pairs.append({"ipc_section": ipc, "bns_section": bns, "offense": offense})

    ipc_count = Counter(p["ipc_section"] for p in pairs)
    off_count = Counter(p["offense"].lower() for p in pairs)
    for p in pairs:
        p["ask_ipc"] = int(ipc_count[p["ipc_section"]] == 1)
        bad_off = (p["bns_section"].startswith("2(") or "ditto" in p["offense"].lower()
                   or len(p["offense"]) < 8 or off_count[p["offense"].lower()] > 1)
        p["ask_offense"] = int(not bad_off)

    with open(ROOT / "data" / "mapping.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["ipc_section", "bns_section", "offense", "ask_ipc", "ask_offense"])
        w.writeheader()
        w.writerows(pairs)
    print(f"{len(pairs)} clean pairs of {len(table)} table rows -> data/mapping.csv")
    print(f"  askable IPC->BNS: {sum(p['ask_ipc'] for p in pairs)}, offense->BNS: {sum(p['ask_offense'] for p in pairs)}")


if __name__ == "__main__":
    main()

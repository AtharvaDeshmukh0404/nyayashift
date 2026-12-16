# Data sources

All section mappings come from official comparison tables published by **CAPT Bhopal** (Central Academy for
Police Training, Ministry of Home Affairs). The PDFs are in `data/raw/`; copies are also hosted by Kerala Prisons:

| Table | File | Public copy |
|---|---|---|
| BNS ↔ IPC | `raw/capt_bns_ipc_comparison.pdf` (byte-identical to `raw/new/comparison_summary_BNS_to_IPC.pdf`) | https://keralaprisons.gov.in/userfiles/act-and-rules/comparison_summary_BNS_to_IPC.pdf |
| BNSS ↔ CrPC | `raw/new/comparison_summary_BNSS_to_CrPC.pdf` | https://keralaprisons.gov.in/userfiles/act-and-rules/comparison_summary_BNSS_to_CrPC.pdf |
| BSA ↔ IEA | `raw/new/comparison_summary_BSA_to_IEA.pdf` | https://keralaprisons.gov.in/userfiles/act-and-rules/comparison_summary_BSA_to_IEA.pdf |

Extracted tables: `bns_ipc_table.csv`, `bnss_crpc_table.csv` (558 rows), `bsa_iea_table.csv` (193 rows).
Mapping pairs: `mapping.csv` (484), `mapping_bnss.csv` (560), `mapping_bsa.csv` (192).
One BSA row (Section 125) is missed by the PDF extractor and is added by hand from the PDF text in `extract_pdf_law.py`.

No mapping was written or filled in by an AI model.

**General replay data:** prompts from Databricks Dolly-15k (CC BY-SA 3.0,
https://huggingface.co/datasets/databricks/databricks-dolly-15k), answered by the base model Qwen3.5-2B itself.

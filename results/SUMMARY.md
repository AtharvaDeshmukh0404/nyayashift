# Results: 484-question BNS/IPC benchmark

Benchmark: `data/test.jsonl`, 484 questions (one per IPC↔BNS mapping row of the CAPT Bhopal
correspondence table), written in wordings never used in training. Scored by `scripts/evaluate.py`.
- **Strict**: exact section including subsection, e.g. `318(4)`
- **Lenient**: main section number, e.g. `318`

All models get the same system prompt. No web search or retrieval is used, and reasoning is off unless stated.
Fairness check: the strongest giant (Gemma 4 31B) was rerun with reasoning effort "high" and up to 6,000 tokens
(about 370k output tokens in total). It returned 8 empty answers; even counting all 8 as correct, it would score 18.2%.

| Model | Params | Strict | Lenient | BNS→IPC | IPC→BNS | Offence→BNS |
|---|---|---|---|---|---|---|
| **NyayaShift (Qwen3.5-2B + LoRA, run 3)** | **2B** | **97.5%** | **98.3%** | 98.2% | 97.8% | 96.1% |
| Gemma 4 31B Instruct, **reasoning effort "high"** | 31B | 16.5% | 26.7% | 11.8% | 18.3% | 20.3% |
| Gemma 4 31B Instruct | 31B | 11.2% | 20.0% | 4.1% | 12.4% | 18.8% |
| GLM 5.2 | large | 4.8% | 14.0% | 1.2% | 6.5% | 7.0% |
| DeepSeek V4 Flash | large MoE | 4.5% | 12.8% | 1.2% | 8.1% | 3.9% |
| Qwen 3.5 397B | 397B | 1.9% | 8.7% | 0.0% | 2.7% | 3.1% |
| Qwen3.5-2B base (no training) | 2B | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

Type columns are strict.

## Training runs (all on Adaption AutoScientist, base model Qwen/Qwen3.5-2B, LoRA)

| Run | Data | Epochs | LR | Steps | Strict | Lenient |
|---|---|---|---|---|---|---|
| 1 | train_final.csv (3,307 rows) | 3 | 1e-4 | 63 | 2.3% | 4.8% |
| 2 | train_v2.csv (12,119 rows, 6–11 phrasings, short answers) | 3 | 2e-4 | 63 | 18.0% | 27.9% |
| **3** | train_v2.csv | 10 | 4e-4 | 210 | **97.5%** | **98.3%** |

## Notes
- **What the test measures:** the model is trained on every section and tested on new wordings of the same facts.
  So it measures recall of the official table, not the ability to work out sections it was never taught.
- **Remaining misses:** the 12 strict misses of run 3 are mostly neighbouring-section or subsection slips
  (e.g. IPC 52 vs 51, BNS 1(4) vs 1(3)).
- **Web-search comparison:** chatbots that use web search can look up the official table and answer correctly.
  NyayaShift's advantage is that it does this offline, it is small (2B), its weights are open, and no data
  leaves the device.

## Robustness checks (run 3 vs base Qwen3.5-2B)

### Messy real-world questions (`data/robust_messy.jsonl`, 60 questions, none seen in training or test)
Hinglish, Devanagari, typos, shorthand ("IPC 420 → BNS ?"), lowercase chat style.

| Model | ipc_to_bns (24) | bns_to_ipc (18) | offense_to_bns (18) | Overall |
|---|---|---|---|---|
| Base Qwen3.5-2B | 0.0% | 0.0% | 0.0% | **0.0%** |
| NyayaShift (run 3) | 83.3% | 94.4% | 94.4% | **90.0%** |

Strict and lenient scores are identical. There are 6 misses. Three of them use the ultra-terse "ipc X new section??" form, and one is "my lawyer said ipc 157…". In those four cases the model answers with an *IPC* section, i.e. it misreads which way to map. The other two misses are an off-by-one (BNS 151 → IPC 123 instead of 124) and a garbled law name ("CSC Section 12" instead of BNS 11).

### General ability (`data/general_qs.jsonl`, 20 non-legal questions, no system prompt)
| Model | Correct | Answers that mention BNS/IPC unprompted |
|---|---|---|
| Base Qwen3.5-2B | 20/20 | 0/20 |
| NyayaShift (run 3) | 18/20 | 1/20 |

Fine-tuning did leave some side effects:
- Answers became very short.
- The model often appends a made-up "(…; formerly …)" note in the style of its training answers, e.g. "Jupiter. (…; formerly Sun.)".
- It got "Romeo and Juliet" wrong ("Baldwin").
- It answered "Father of the Indian Constitution" with "BNS Section 1(1)".

Bottom line: use the adapter for IPC↔BNS questions and use the base model for anything else. This is documented as a limitation in the model card.

## Run 4: fixing catastrophic forgetting (general-data replay)

Run 3 forgot part of its general behaviour. It added made-up "(…; formerly …)" notes to everyday answers and squeezed every answer down to one line. For run 4, the training data was `data/train_v3.csv`: the same 12,119 legal rows plus 970 general rows. Those general rows are Dolly-15k prompts (CC BY-SA 3.0) answered by the **base** Qwen3.5-2B itself (self-distillation). 530 answers that hit the 512-token limit were dropped. Hyperparameters were identical to run 3, and Adaption stopped after 1 iteration with a win rate of 0.964.

Run id `158dae85-52ce-4b89-aed4-e1920ae6ef4f`, dataset `02f19169-6afc-4832-aacc-7015a3104f55`.

| Test | Base | Run 3 | Run 4 |
|---|---|---|---|
| Legal test (484), strict / lenient | 0.0 / 0.0% | 97.5 / 98.3% | **97.1 / 97.9%** |
| Messy questions (60), strict / lenient | 0 / 0% | 90.0 / 90.0% | **90.0 / 91.7%** |
| General 20 (keyword) | 20/20 | 18/20 | **19/20** |
| General 150 (Gemma-4-31B judge vs human reference) | 42.0% | 36.7% | **37.3%** |
| General 150: legal-style leaks (BNS/IPC/"formerly") | 0 | **52** | **2** (both are normal uses of "formerly") |
| General 150: median answer length (chars) | 1,911 | 101 | 1,605 |

How to read the results:
- **Replay removed the legal-style leaks:** 52 → 2.
- **It restored the base model's normal answer style**, with answer lengths back near base.
- **The legal cost is 2 questions out of 484.**
- **The judged-correctness gap to base (42.0 vs 37.3) is not statistically significant.** Only 25 questions get different verdicts for base and run 4: 16 favour base and 9 favour run 4 (McNemar p ≈ 0.23). Spot checks show near-identical answers getting different verdicts, e.g. both models say "Charles III". The judge is noisy on long answers.
- **Run 4 is the release candidate.**

## Run 5: casual phrasings + bare BNS numbers

Training data was `data/train_run5.csv` (19,911 rows): run 4's data plus 6,822 rows. The new rows are casual, Hinglish and Hindi phrasings, plus bare BNS numbers ("bns 316"); a bare-number answer lists every part of the section and the IPC section each part came from. Everything comes from the official table. Hyperparameters were the same as before; win rate 0.984 after 1 iteration.

Run id `6129963d-5e0e-4b92-92a5-0884aad31983`, dataset `8db5116b-da8d-44e7-9d5f-a3b1e6ac431a`.

**Fresh messy test** (`data/robust_messy_v2.jsonl`, 105 questions). Its wordings were written before the run 5 training templates, and the build script rejects any shared wording. The old `robust_messy.jsonl` is not a valid test for run 5, because the run 5 templates were designed after its misses were seen.

| Test | Base | Run 3 | Run 4 | Run 5 |
|---|---|---|---|---|
| Legal test (484), strict / lenient | 0.0 / 0.0 | 97.5 / 98.3 | 97.1 / 97.9 | **98.1 / 98.6** |
| Fresh messy (105), strict / lenient | 0.0 / 1.0 | 74.3 / 87.6 | 66.7 / 79.0 | **89.5 / 98.1** |
| of which bare BNS number (15), strict / lenient | 0 / 0 | 0 / 80.0 | 0 / 66.7 | **46.7 / 93.3** |
| Old messy (60) | 0 | 90.0 | 90.0 | 100 (not a valid test for run 5) |
| General 20 | 20/20 | 18/20 | 19/20 | 19/20 (answered "Father of the Constitution" with "BNS 1(3)") |
| General 150, judged | 42.0% | 36.7% | 37.3% | 34.7% |
| General 150, legal-style leaks | 0 | 52 | 2 | 1 |

How to read the general results:
- **Run 5 vs run 4:** the general-150 difference is noise (11 vs 7 disagreements, p = 0.48).
- **Run 5 vs base:** the gap is borderline (20 vs 9, p = 0.06). The share of general replay data fell from 7% (run 4) to 5% (run 5). Run 6 raises the replay data to counter this.

## Run 6: adding BNSS (CrPC) and BSA (Indian Evidence Act)

Sources: the CAPT Bhopal correspondence tables for BNSS↔CrPC and BSA↔IEA, by the same author as the BNS table. They are hosted at keralaprisons.gov.in, where the BNS copy is byte-identical to ours, and are extracted with `scripts/extract_pdf_law.py`.

Mappings: 560 BNSS pairs and 192 BSA pairs (`scripts/make_mapping_law.py`). From these, `scripts/build_law_data.py` produced 21,711 training rows, plus held-out tests in wordings never used for training: `test_bnss` (555), `test_bsa` (191) and `robust_laws` (80 casual).

Training data was `data/train_run6.csv` (45,704 rows): run 5's data, the law rows, and general replay counted twice (11.1% of the mix). Training ran 10 epochs in 320 steps; win rate 0.961.

Run id `d784f844-b0b2-484c-8f67-627d60fac32b`, dataset `dc8dfb73-4161-4b1d-9c4c-144236c7863a`.

| Test | Base | Run 5 | Run 6 |
|---|---|---|---|
| BNSS↔CrPC (555), strict | 0.9% | 0.0% | **98.0%** |
| BSA↔IEA (191), strict / lenient | 0.5% | 0.5% | **96.3 / 96.9%** |
| Casual BNSS/BSA (80), strict | 0.0% | 0.0% | **95.0%** (93.8% with the later law-aware scorer) |
| BNS main (484), strict / lenient | 0.0% | 98.1 / 98.6% | 97.7 / 97.9% |
| Fresh BNS messy (105), strict / lenient | 0.0 / 1.0% | 89.5 / 98.1% | 74.3 / 84.8% |
| General 20 | 20/20 | 19/20 | 17/20 (one miss is a 150-token cut-off) |
| General 150, judged | 42.0% | 34.7% | 34.0% (vs base: p = 0.04; vs run 5: p = 1.0) |
| General 150, leaks | 0 | 1 | 1 |

Findings:
- **Law confusion.** Casual IPC→BNS questions fell from 96.7% to 63.3%, and every miss names the wrong law (BNSS or BSA). The misses come from law names written in Devanagari ("आईपीसी … बीएनएस") and from the generic word "sanhita", none of which appeared in training. With three similar laws, the model relies on surface cues.
- **General replay.** Doubling the general replay (11% of the mix) did not move general ability (34.0% vs 34.7%). The gap to base is now statistically significant but modest.

## Run 7: fixing law confusion (law-name variety)

Run 7 is the run 6 data plus 7,139 rows that vary how each law is named: Hindi-script acronyms and full names, "new code", or no new-law name at all. The fresh test `robust_v3.jsonl` (135 questions, 45 per law) was written BEFORE this training data, and the build script checks that no wording is shared between them. Scoring is law-aware: an answer that names the wrong law first is counted as wrong.

Adaption run 3b8bd825-da0f-4c57-8d0a-1835f4f3e6b2, dataset 83e4cfd3, 52,843 rows, best win rate 0.980.

| Test | Run 6 | Run 7 |
|---|---|---|
| **Fresh v3 (135), strict** | 57.8% | **92.6%** |
| v3 BNS / BNSS / BSA | 60.0 / 57.8 / 55.6 | **97.8 / 91.1 / 88.9** |
| BNS main (484), strict / lenient | 97.7 / – | 97.7 / 98.3 |
| BNSS (555) | 98.0% | **98.6%** |
| BSA (191) | 96.3% | **97.4%** |
| Casual BNSS/BSA (80), law-aware | 93.8% | **97.5%** |
| Messy v2 (105, seen), strict / lenient | 74.3 / 84.8 | 82.9 / 96.2 |
| General-20 | 17/20 | 18/20 |
| General-150 judged (base 42.0%) | 34.0% | 35.3% |
| General-150 legal-style leaks | 1 | 1 |

Run 7 fixes the law confusion without losing anything on the legal tests. General ability is still about 7 points below the base model. One of the two general-20 misses is a law leak: "Father of the Indian Constitution" was answered with "BNSS Section 5". The other is a hallucinated name for India's first Prime Minister.

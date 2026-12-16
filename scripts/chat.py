"""Talk to NyayaShift (Qwen3.5-2B + LoRA adapter) on your own machine. Fully offline once the
base model is in the Hugging Face cache.

  python scripts/chat.py                 # chat in the terminal
  python scripts/chat.py --web           # chat in the browser at http://127.0.0.1:7860
  python scripts/chat.py --adapter models/run3     # try another adapter
  python scripts/chat.py --no-adapter    # the untouched base model, for comparison
  python scripts/chat.py --no-check      # model only, no official-table check

Modes: Auto (default) uses legal mode only when the message looks legal (mentions IPC/BNS, a
section, an offence...), so small talk gets a normal reply. Legal mode = the benchmark system prompt.

Official-table check: after each legal answer, the app looks up the section(s) in the official CAPT
Bhopal correspondence table (data/mapping.csv) and shows the entry, with a tick if the model agrees.
This is an app-level safety net; the benchmark numbers are the model alone, without it.
Each question is answered on its own (no memory of earlier turns), which is how the model was trained.
"""
import argparse
import csv
import re
import sys
import threading
from collections import defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import SECTION_RE, main_section, norm  # noqa: E402
from run_hf import SYSTEM, load_model  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BASE = "Qwen/Qwen3.5-2B"
MODES = ["Auto", "Legal", "General"]

LAW = {"IPC": r"(?:ipc|i\.p\.c\.?|indian\s+penal\s+code)", "BNS": r"(?:bns|bharatiya\s+nyaya\s+sanhita)"}
SEC = r"(\d{1,3}(?:-?[A-Z]{1,2})?)\s*((?:\(\s*[0-9a-z]+\s*\))*)"
LEGAL_WORDS = re.compile(
    r"\b(ipc|bns|section|sec|dhara|dafa|kanoon|penal|sanhita|offen[cs]e|crime|criminal|punish\w*|fir|"
    r"charge[ds]?|accused|murder|theft|rape|cheating|assault|kidnap\w*|dowry|bail|cognizable|"
    r"defamation|forgery|robbery|extortion|hurt|abetment|conspiracy|trespass)\b", re.I)


# ---------- official table ----------
class Table:
    def __init__(self, path=ROOT / "data" / "mapping.csv"):
        self.by = {"IPC": defaultdict(list), "BNS": defaultdict(list)}
        with open(path, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                row = (norm(r["ipc_section"]), norm(r["bns_section"]), r["offense"])
                self.by["IPC"][main_section(row[0])].append(row)
                self.by["BNS"][main_section(row[1])].append(row)

    def lookup(self, law, sec):
        """Rows for a section; with a subsection given, prefer the exact subsection if it exists."""
        rows = self.by[law].get(main_section(norm(sec)), [])
        idx = 0 if law == "IPC" else 1
        exact = [r for r in rows if r[idx] == norm(sec)]
        return exact or rows


def find_refs(text):
    """[(law, section)] mentioned in the question: 'ipc 406', 'BNS Section 103(1)', 'section 420 of IPC'."""
    refs = []
    for law, pat in LAW.items():
        for m in re.finditer(rf"\b{pat}\s*(?:section|sec\.?|s\.)?\s*{SEC}", text, re.I):
            refs.append((m.start(), law, m.group(1) + m.group(2)))
        for m in re.finditer(rf"\b(?:section|sec\.?)\s*{SEC}\s*(?:of\s+)?(?:the\s+)?{pat}", text, re.I):
            refs.append((m.start(), law, m.group(1) + m.group(2)))
    seen, out = set(), []
    for _, law, sec in sorted(refs):
        if (law, norm(sec)) not in seen:
            seen.add((law, norm(sec)))
            out.append((law, norm(sec)))
    return out


def cited(answer, law):
    """Sections of `law` the model's answer explicitly names (e.g. 'BNS Section 316(2)')."""
    return [norm(m.group(1) + m.group(2))
            for m in re.finditer(rf"{LAW[law]}[^0-9]{{0,25}}{SECTION_RE.pattern}", answer, re.I)]


def check(question, answer, table):
    """Markdown lines comparing the answer with the official table."""
    lines = []
    refs = find_refs(question)
    for law, sec in refs:
        other = "BNS" if law == "IPC" else "IPC"
        rows = table.lookup(law, sec)
        if not rows:
            lines.append(f"📖 {law} {sec} is not in the official correspondence table "
                         f"(it may be repealed, or not a valid section number).")
            continue
        idx = 1 if other == "BNS" else 0
        targets = {main_section(r[idx]) for r in rows}
        said = {main_section(s) for s in cited(answer, other)}
        ok = bool(targets & said)
        entries = "; ".join(f"{law} {r[1 - idx]} → **{other} {r[idx]}** ({r[2]})" for r in rows[:4])
        more = f" …and {len(rows) - 4} more" if len(rows) > 4 else ""
        verdict = "✅ the model agrees." if ok else "⚠️ the model's answer differs: go by the official table."
        lines.append(f"📖 Official table: {entries}{more}. {verdict}")
    if not refs:  # offence question: show what the official table says about the section(s) the model cited
        for law in ("BNS", "IPC"):
            secs = list(dict.fromkeys(cited(answer, law)))[:2]
            for sec in secs:
                rows = table.lookup(law, sec)
                if rows:
                    lines.append("📖 Official table: " + "; ".join(
                        f"BNS {r[1]} = {r[2]} (was IPC {r[0]})" for r in rows[:3]) +
                        ". Check it matches your offence.")
                else:
                    lines.append(f"📖 {law} {sec} is not in the official table: treat this answer with caution.")
            if secs:
                break
    return "\n\n".join(lines)


def is_legal(text):
    return bool(find_refs(text) or LEGAL_WORDS.search(text))


# ---------- model ----------
def make_answerer(tok, model, table=None):
    from transformers import TextIteratorStreamer

    def answer(question, mode="Auto", max_new_tokens=512):
        """Yields the reply as it grows (streaming), then the reply plus the official-table check."""
        legal = mode == "Legal" or (mode == "Auto" and is_legal(question))
        msgs = ([{"role": "system", "content": SYSTEM}] if legal else []) + \
               [{"role": "user", "content": question}]
        inputs = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                         return_dict=True, enable_thinking=False).to(model.device)
        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
        kw = dict(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                  pad_token_id=tok.eos_token_id, streamer=streamer)
        t = threading.Thread(target=model.generate, kwargs=kw)
        t.start()
        text = ""
        for piece in streamer:
            text += piece
            yield text
        t.join()
        if legal and table is not None:
            note = check(question, text, table)
            if note:
                yield text.rstrip() + "\n\n---\n" + note

    return answer


def terminal(answer):
    mode = "Auto"
    print("\nNyayaShift ready. Ask about IPC <-> BNS sections, or anything else.")
    print("Commands: /mode auto|legal|general (now Auto), /quit\n")
    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q == "/quit":
            break
        if q.startswith("/mode"):
            arg = q.split()[-1].capitalize()
            mode = arg if arg in MODES else mode
            print(f"[mode: {mode}]\n")
            continue
        print("NyayaShift: ", end="", flush=True)
        shown = ""
        for text in answer(q, mode):
            if text.startswith(shown):
                print(text[len(shown):], end="", flush=True)
            shown = text
        print("\n")


def web(answer, label):
    import gradio as gr

    def respond(message, history, mode):
        yield from answer(message, mode)

    gr.ChatInterface(
        respond,
        title="NyayaShift: IPC ↔ BNS, offline",
        description=(f"Running locally: {label}. Ask which BNS section replaced an IPC section, the reverse, "
                     "or which section covers an offence. Each question is answered on its own. Legal answers "
                     "are checked against the official CAPT Bhopal table. Not legal advice."),
        additional_inputs=[gr.Radio(MODES, value="Auto", label="Mode (Auto = legal mode only for legal questions)")],
        examples=[["IPC 420 is now which BNS section?", "Auto"],
                  ["Which IPC section was BNS 103(1) before 2024?", "Auto"],
                  ["Under the new law, what section covers dowry death?", "Auto"],
                  ["Explain photosynthesis in two sentences.", "Auto"]],
    ).launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="atharvadeshmukh04/NyayaShift", help="HF repo id or local adapter folder")
    ap.add_argument("--no-adapter", action="store_true", help="plain base model")
    ap.add_argument("--no-check", action="store_true", help="don't show the official-table check")
    ap.add_argument("--web", action="store_true", help="browser UI instead of terminal")
    a = ap.parse_args()

    adapter = None if a.no_adapter else a.adapter
    print(f"Loading {BASE}" + (f" + {adapter}" if adapter else " (no adapter)") + " ...")
    tok, model = load_model(BASE, adapter)
    answer = make_answerer(tok, model, None if a.no_check else Table())
    label = f"{BASE} + {Path(adapter).name}" if adapter else f"{BASE} (base)"
    web(answer, label) if a.web else terminal(answer)


if __name__ == "__main__":
    main()

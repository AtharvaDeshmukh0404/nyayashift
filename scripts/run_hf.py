"""Generate predictions on data/test.jsonl with a Hugging Face model.

Use the SAME script for the base model and the fine-tuned model, so the comparison is fair.

Needs: pip install transformers torch accelerate peft
(No local GPU? Run this in a free Kaggle or Colab notebook; it's the same command.)

Usage: python scripts/run_hf.py --model <hf-model-id> --out results/base.jsonl [--limit 20]
       python scripts/run_hf.py --model <hf-model-id> --adapter models/run1 --out results/finetuned.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows console can't print → or Hindi otherwise

ROOT = Path(__file__).resolve().parent.parent
SYSTEM = ("You are an expert on Indian criminal law. Answer with the exact section number "
          "first, then a one-sentence explanation.")


def attach_adapter(model, adapter_dir):
    """Load a LoRA adapter, fixing layer names if needed, and verify it really loaded.

    Adaption trains Qwen3.5 as the multimodal class (layers under `model.language_model.`), but
    AutoModelForCausalLM gives the text-only class (layers under `model.`). Same weights, different
    names, so we rename the adapter's keys to match whichever class was loaded. Without this,
    PEFT silently leaves every LoRA matrix at zero and you'd be testing the untrained model."""
    from peft import PeftConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file

    if not Path(adapter_dir).is_dir():  # a Hugging Face repo id, e.g. atharvadeshmukh04/NyayaShift
        from huggingface_hub import snapshot_download
        adapter_dir = snapshot_download(adapter_dir)
    sd = load_file(str(Path(adapter_dir) / "adapter_model.safetensors"))
    has_lm = any(".language_model." in n for n, _ in model.named_modules())
    if not has_lm:
        sd = {k.replace(".model.language_model.", ".model."): v for k, v in sd.items()}

    model = get_peft_model(model, PeftConfig.from_pretrained(adapter_dir))
    res = set_peft_model_state_dict(model, sd)
    lora_b = [p for n, p in model.named_parameters() if "lora_B" in n]
    nonzero = sum(int(p.float().abs().sum() > 0) for p in lora_b)
    print(f"[adapter] {len(lora_b)} LoRA matrices attached, {nonzero} non-zero, "
          f"{len(res.unexpected_keys)} unexpected keys")
    if not lora_b or nonzero != len(lora_b) or res.unexpected_keys:
        raise SystemExit("Adapter did not load correctly onto the base model.")
    return model


def load_model(model_id, adapter=None):
    """Tokenizer + model in bf16 on the GPU, with the LoRA adapter attached if given."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    tok = AutoTokenizer.from_pretrained(model_id)
    load = dict(dtype=torch.bfloat16, device_map="auto", use_kernels=False)  # hub kernels need triton (no Windows)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **load)
    except ValueError:  # multimodal checkpoints (e.g. Qwen3.5) -> load the full model, we only feed it text
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(model_id, **load)
    if adapter:
        model = attach_adapter(model, adapter)
    model.eval()
    return tok, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="base model id, e.g. meta-llama/Llama-3.2-3B-Instruct")
    ap.add_argument("--adapter", help="folder with the LoRA adapter downloaded from Adaption (optional)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--questions", default=str(ROOT / "data" / "test.jsonl"), help="JSONL of questions (default: the test set)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions (quick test)")
    ap.add_argument("--no-system", action="store_true", help="ask without the system prompt (training data had none)")
    ap.add_argument("--max-new-tokens", type=int, default=80)
    ap.add_argument("--batch", type=int, default=1, help="questions per forward pass (>1 = faster, left-padded)")
    args = ap.parse_args()

    import torch

    tok, model = load_model(args.model, args.adapter)

    with open(args.questions, encoding="utf-8") as f:
        tests = [json.loads(l) for l in f if l.strip()]
    if args.limit:
        tests = tests[: args.limit]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    if args.batch > 1:
        return run_batched(args, tok, model, tests)
    with open(args.out, "w", encoding="utf-8") as out:
        for i, ex in enumerate(tests, 1):
            msgs = ([] if args.no_system else [{"role": "system", "content": SYSTEM}]) + \
                   [{"role": "user", "content": ex["question"]}]
            inputs = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                             return_dict=True,
                                             enable_thinking=False,  # Qwen3.x: answer directly, no <think> block
                                             ).to(model.device)
            with torch.no_grad():
                gen = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                                     pad_token_id=tok.eos_token_id)
            pred = tok.decode(gen[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            out.write(json.dumps({"id": ex["id"], "prediction": pred}, ensure_ascii=False) + "\n")
            print(f"[{i}/{len(tests)}] {ex['question'][:60]}... -> {pred[:60]!r}")


def run_batched(args, tok, model, tests):
    """Same greedy generation, several questions at once. Rows also record `finished`
    (False = hit max_new_tokens before the model stopped). Resumes: ids already in --out are skipped."""
    import torch

    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    done = set()
    if Path(args.out).exists():
        done = {json.loads(l)["id"] for l in open(args.out, encoding="utf-8") if l.strip()}
    todo = [ex for ex in tests if ex["id"] not in done]
    # similar lengths together = less padding
    todo.sort(key=lambda ex: len(ex["question"]))
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    with open(args.out, "a", encoding="utf-8") as out:
        for s in range(0, len(todo), args.batch):
            chunk = todo[s:s + args.batch]
            texts = [tok.apply_chat_template(
                ([] if args.no_system else [{"role": "system", "content": SYSTEM}]) +
                [{"role": "user", "content": ex["question"]}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False) for ex in chunk]
            inputs = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            with torch.no_grad():
                gen = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                                     pad_token_id=tok.pad_token_id)
            new = gen[:, inputs["input_ids"].shape[1]:]
            for ex, row in zip(chunk, new):
                finished = any(int(t) in eos for t in row)
                pred = tok.decode(row, skip_special_tokens=True)
                out.write(json.dumps({"id": ex["id"], "prediction": pred, "finished": finished},
                                     ensure_ascii=False) + "\n")
            out.flush()
            print(f"[{len(done) + s + len(chunk)}/{len(tests)}] batch done", flush=True)


if __name__ == "__main__":
    main()

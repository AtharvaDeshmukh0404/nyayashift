"""Build the public release folder (models/release) from the run 7 adapter.

Adaption saves the LoRA keys for the multimodal Qwen3.5 class (`model.language_model.layers...`)
and points at `togethercomputer/Qwen3.5-2B`. For the release we rename the keys to the text-only
class and point at `Qwen/Qwen3.5-2B`, so plain `PeftModel.from_pretrained` works for everyone.
The weights themselves are unchanged.
"""
import json
import shutil
from pathlib import Path

from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "models" / "run7"
OUT = ROOT / "models" / "release"

OUT.mkdir(parents=True, exist_ok=True)
sd = load_file(str(SRC / "adapter_model.safetensors"))
sd = {k.replace(".model.language_model.", ".model."): v.contiguous() for k, v in sd.items()}
save_file(sd, str(OUT / "adapter_model.safetensors"), metadata={"format": "pt"})

cfg = json.loads((SRC / "adapter_config.json").read_text())
cfg["base_model_name_or_path"] = "Qwen/Qwen3.5-2B"
cfg["exclude_modules"] = None  # only listed vision-tower modules, which the text-only model lacks
(OUT / "adapter_config.json").write_text(json.dumps(cfg, indent=2))

for name in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"]:
    shutil.copy2(SRC / name, OUT / name)
shutil.copy2(ROOT / "MODEL_CARD.md", OUT / "README.md")
print("release ->", OUT, sorted(p.name for p in OUT.iterdir()))

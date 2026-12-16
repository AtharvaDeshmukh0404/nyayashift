"""Upload a verified CSV to Adaption *raw* (no rewriting) and train it with AutoScientist.

Raw mode = Adaption trains on our rows exactly as they are. No adaptation, no augmentation, so no
chance of section numbers being changed (see scripts/verify_adapted.py for why that matters).

Needs: pip install adaption, and ADAPTION_API_KEY set in your environment.

Usage:
  python scripts/adaption_train.py upload data/adapted_v1_verified.csv     # upload only, prints dataset id
  python scripts/adaption_train.py plan   <dataset_id>                      # shows hyperparams, launches nothing
  python scripts/adaption_train.py launch <dataset_id> [--iters 3]          # starts training (spends credits)
  python scripts/adaption_train.py status <run_id>
  python scripts/adaption_train.py download <run_id> models/run1           # LoRA adapter -> folder
"""
import argparse
import json
import os
import tarfile
from pathlib import Path

from adaption import Adaption

MODEL = "Qwen/Qwen3.5-2B"  # Llama 3.2 3B is not in Adaption's live model list
ROOT = Path(__file__).resolve().parent.parent

# Read ADAPTION_API_KEY from a private .env file (git-ignored) if it isn't already in the environment.
_env = ROOT / ".env"
if not os.environ.get("ADAPTION_API_KEY") and _env.exists():
    for line in _env.read_text(encoding="utf-8").splitlines():
        k, _, v = line.partition("=")
        if k.strip() == "ADAPTION_API_KEY":
            os.environ["ADAPTION_API_KEY"] = v.strip().strip('"')


def show(obj):
    try:
        print(json.dumps(obj.model_dump() if hasattr(obj, "model_dump") else obj, indent=2, default=str))
    except Exception:
        print(obj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["upload", "plan", "launch", "status", "download", "models"])
    ap.add_argument("arg", nargs="?")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=0, help="rows per step (0 = AutoScientist's 'max')")
    ap.add_argument("--rank", type=int, default=0, help="LoRA rank; alpha = 2x rank (0 = default 16)")
    a = ap.parse_args()
    client = Adaption()

    if a.cmd == "models":
        show(client.autoscientist.list_models())

    elif a.cmd == "upload":
        ds = client.datasets.upload_file(a.arg, processing_mode="raw",
                                         column_mapping={"prompt": "prompt", "completion": "completion"})
        client.datasets.wait_for_completion(ds.dataset_id)
        print("dataset_id:", ds.dataset_id)

    elif a.cmd == "plan":
        show(client.autoscientist.recommend_hyperparams(dataset_id=a.arg, model=MODEL))

    elif a.cmd == "launch":
        run = client.autoscientist.create(
            dataset_id=a.arg,
            model=MODEL,
            training_method="instruction",  # SFT
            max_iterations=a.iters,
            # 3 epochs + LoRA lr 1e-4: memorising ~480 exact section numbers needs more than the
            # recommended 1 epoch @ 1e-5. Everything else stays at AutoScientist's recommendation.
            hyperparams={"training_type": "lora", "n_epochs": a.epochs, "learning_rate": a.lr,
                         **({"batch_size": a.batch} if a.batch else {}),
                         **({"lora_r": a.rank, "lora_alpha": 2 * a.rank} if a.rank else {})},
            # augmentation_* omitted on purpose: 0 = no synthetic rows
        )
        print("run_id:", run.id)
        show(run)

    elif a.cmd == "status":
        show(client.autoscientist.get(a.arg))

    elif a.cmd == "download":
        out = Path(a.out or "models/run1")
        out.mkdir(parents=True, exist_ok=True)
        tar_path = out / "checkpoint.tar.gz"
        with client.autoscientist.with_streaming_response.download(a.arg) as resp:
            resp.stream_to_file(tar_path)
        with open(tar_path, "rb") as f:
            is_zstd = f.read(4) == b"\x28\xb5\x2f\xfd"  # Adaption sends zstd-compressed tar
        if is_zstd:
            import zstandard  # pip install zstandard
            with open(tar_path, "rb") as f, zstandard.ZstdDecompressor().stream_reader(f) as r, \
                    tarfile.open(fileobj=r, mode="r|") as t:
                t.extractall(out, filter="data")
        else:
            with tarfile.open(tar_path) as t:
                t.extractall(out, filter="data")
        tar_path.unlink()
        print("extracted to", out, "->", sorted(p.name for p in out.rglob("*") if p.is_file())[:20])


if __name__ == "__main__":
    main()

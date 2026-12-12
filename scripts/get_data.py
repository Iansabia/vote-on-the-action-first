"""Download everything the pipeline needs into data/ and models/, using YOUR Hugging Face login.

    hf auth login          # a token whose account has accepted the licenses below
    python scripts/get_data.py            # test event list + base model + judge
    python scripts/get_data.py --train    # also the train/val event list with labels (needed for training)

Nothing from the dataset is stored in this repo. Before running this you must accept, on Hugging Face:
  - the NVIDIA Autonomous Vehicle Dataset License on nvidia/PhysicalAI-Autonomous-Vehicles (gated)
  - the license of the base model nvidia/Alpamayo-1.5-10B
Camera clips are fetched later, per clip, by rt/cache_events.py with the same login.
"""
import argparse
import json
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parent.parent
DATA, MODELS = ROOT / "data", ROOT / "models"
CHALLENGE_SPACE = "nvidia/PhysicalAI-AV-OOD-Reasoning-Challenge-2026"
DATASET = "nvidia/PhysicalAI-Autonomous-Vehicles"


def patch_config(path: Path):
    """The only change to the base model: two config lines. No weights change.
    attn_implementation flash_attention_2 -> sdpa (runs on any GPU and on Apple MPS), and
    vlm_name_or_path -> Qwen/Qwen3-VL-8B-Instruct (used only for the processor and config, same vocabulary)."""
    cfg = json.loads(path.read_text())
    if not (path.parent / "config.json.orig").exists():
        shutil.copy(path, path.parent / "config.json.orig")

    def walk(d):
        if isinstance(d, dict):
            for k, v in d.items():
                if k == "attn_implementation" and v == "flash_attention_2":
                    d[k] = "sdpa"
                elif k == "vlm_name_or_path":
                    d[k] = "Qwen/Qwen3-VL-8B-Instruct"
                else:
                    walk(v)
        elif isinstance(d, list):
            for v in d:
                walk(v)

    walk(cfg)
    path.write_text(json.dumps(cfg, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true", help="also fetch the train/val event list (gated, has labels)")
    ap.add_argument("--no-models", action="store_true", help="skip the base model and the judge")
    a = ap.parse_args()
    DATA.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    # Test event list (clip ids and event start times, no labels), published with the challenge.
    p = hf_hub_download(CHALLENGE_SPACE, "ood_reasoning_test.parquet", repo_type="space")
    shutil.copy(p, DATA / "ood_reasoning_test.parquet")
    print("data/ood_reasoning_test.parquet ready")

    if a.train:  # train + val events with their chain-of-causation labels (gated dataset)
        p = hf_hub_download(DATASET, "reasoning/ood_reasoning.parquet", repo_type="dataset")
        shutil.copy(p, DATA / "ood_reasoning.parquet")
        print("data/ood_reasoning.parquet ready")

    if not a.no_models:
        mdir = MODELS / "Alpamayo-1.5-10B"
        snapshot_download("nvidia/Alpamayo-1.5-10B", local_dir=mdir,
                          allow_patterns=["*.safetensors", "*.json", "LICENSE"])
        patch_config(mdir / "config.json")
        print("models/Alpamayo-1.5-10B ready (config patched)")
        snapshot_download("wayveai/Lingo-Judge", local_dir=MODELS / "Lingo-Judge")
        print("models/Lingo-Judge ready")


if __name__ == "__main__":
    main()

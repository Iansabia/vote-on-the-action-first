"""Optional: run the pipeline on Modal's rented GPUs (billed per second, nothing while idle).
Needs your own Modal account, a Modal secret named "hf-token" holding a Hugging Face token that has accepted the
dataset and model licenses, and the files from scripts/get_data.py on this machine.
Two volumes mirror the repo layout: nvav-data -> /root/nvav/data, nvav-models -> /root/nvav/models.
The model and the camera frames come straight from Hugging Face (Modal secret "hf-token").

  modal run modal_app.py::prepare                          # model + parquet + frame cache (CPU only)
  modal run modal_app.py::train --run smoke --args "--limit 24 --epochs 1 --val 8"
  modal run modal_app.py::train --run v1                   # full LoRA SFT
  modal run modal_app.py::generate --run sft_v1_off+0.5 --split val --offset 0.5 --lora v1/lora_ep2.pt
  modal volume get nvav-data runs/<run>/<split>.jsonl ../data/runs/<run>/   (results back to the Mac)
"""
import shlex
import shutil
import subprocess
from pathlib import Path

import modal

ROOT = "/root/nvav"
LOCAL = Path(__file__).resolve().parent.parent
GPU = "H100"  # ~2x an A100 per second, about the same cost per job, faster turnaround

app = modal.App("nvav")
data_vol = modal.Volume.from_name("nvav-data", create_if_missing=True)
model_vol = modal.Volume.from_name("nvav-models", create_if_missing=True)
VOLS = {f"{ROOT}/data": data_vol, f"{ROOT}/models": model_vol}


def _code_only(p: Path) -> bool:  # ignore everything in rt/ except the python sources
    return p.suffix != ".py" or ".venv" in p.parts or "__pycache__" in p.parts


image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.8.0", "torchvision==0.23.0", "transformers==4.57.1", "accelerate>=1.12.0",
                 "av>=16.0.1", "einops>=0.8.2", "hydra-colorlog>=1.2.0", "hydra-core>=1.3.7",
                 "pandas>=3.0.6", "physical-ai-av==0.2.0", "pillow>=13.0.0", "pyarrow>=26.0.0",
                 "remotezip>=0.12.6", "hf_transfer")
    .env({"NVAV_DEV": "cuda", "HF_HOME": f"{ROOT}/models/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1",
          "PYTHONPATH": f"{ROOT}/alpamayo-src/src:{ROOT}/rt", "PYTHONUNBUFFERED": "1"})
    .add_local_file(LOCAL / "models/Alpamayo-1.5-10B/config.json", "/root/patched/config.json")
    .add_local_file(LOCAL / "data/ood_reasoning.parquet", "/root/patched/ood_reasoning.parquet")
    .add_local_file(LOCAL / "data/ood_reasoning_test.parquet", "/root/patched/ood_reasoning_test.parquet")
    .add_local_dir(LOCAL / "alpamayo-src/src", f"{ROOT}/alpamayo-src/src")
    .add_local_dir(LOCAL / "rt", f"{ROOT}/rt", ignore=_code_only)
)


def _sh(cmd):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=f"{ROOT}/rt", check=True)


@app.function(image=image, volumes=VOLS, secrets=[modal.Secret.from_name("hf-token")],
              cpu=16, memory=32768, timeout=4 * 3600)
def prepare(splits: str = "train,val,test"):
    import os
    import shutil

    from huggingface_hub import snapshot_download
    for f in ("ood_reasoning.parquet", "ood_reasoning_test.parquet"):
        shutil.copy(f"/root/patched/{f}", f"{ROOT}/data/{f}")
    mdir = f"{ROOT}/models/Alpamayo-1.5-10B"
    snapshot_download("nvidia/Alpamayo-1.5-10B", local_dir=mdir,
                      allow_patterns=["*.safetensors", "*.json", "LICENSE"])
    shutil.copy("/root/patched/config.json", f"{mdir}/config.json")  # sdpa + ungated Qwen3-VL config
    model_vol.commit()
    print("model ready:", sorted(os.listdir(mdir)), flush=True)
    _sh(["python", "cache_events.py", "--splits", *splits.split(","), "--workers", "16",
         "--max-gb", "400", "--min-free-gb", "1", "--nice", "0"])
    data_vol.commit()


def _pack_clip(d: Path) -> int:
    """Write <clip>/pack.tar holding the clip's cache files (cached_loader reads it in one go)."""
    import os
    import tarfile
    if (d / "pack.tar").exists():
        return 0
    tmp = Path("/tmp") / f"{d.name}.tar"
    with tarfile.open(tmp, "w") as tf:
        for root, dirs, files in os.walk(d):
            dirs[:] = sorted(x for x in dirs if x != "full")
            for f in sorted(files):
                p = Path(root) / f
                if f != "pack.tar":
                    tf.add(p, arcname=p.relative_to(d).as_posix())
    shutil.copyfile(tmp, d / "pack.tar")
    tmp.unlink()
    return 1


@app.function(image=image, volumes=VOLS, cpu=0.5, memory=1024, timeout=2 * 3600)
def pack(dirs: list[str]) -> int:
    n = sum(_pack_clip(Path(d)) for d in dirs)
    data_vol.commit()
    return n


@app.function(image=image, volumes=VOLS, cpu=0.5, memory=1024, timeout=3 * 3600)
def pack_all(splits: str = "train,val,test", containers: int = 64):
    """Bundle every cached clip into one pack.tar. A container opens Volume files one at a time
    (~0.23 s each, threads don't help), so the ~200k small files are split over many containers."""
    import os
    dirs = [f"{ROOT}/data/cache/{s}/{c}" for s in splits.split(",")
            for c in sorted(os.listdir(f"{ROOT}/data/cache/{s}"))]
    print(f"packing {len(dirs)} clips on {containers} containers", flush=True)
    print("packed", sum(pack.map([dirs[i::containers] for i in range(containers)])), "clips", flush=True)


# 16 cores feed the GPU (sft.py --workers); 3 h cap so a slow run can't eat the $30 credit
@app.function(image=image, volumes=VOLS, gpu=GPU, cpu=16, memory=65536, timeout=3 * 3600)
def train(run: str = "v1", args: str = ""):
    try:
        _sh(["python", "sft.py", "--out", f"{ROOT}/data/sft/{run}", *shlex.split(args)])
    finally:
        data_vol.commit()


@app.function(image=image, volumes=VOLS, gpu=GPU, cpu=8, memory=65536, timeout=8 * 3600)
def generate(run: str, split: str = "val", offset: float = 0.0, n: int = 16, lora: str = "", limit: int = 0):
    cmd = ["python", "run_events.py", "--split", split, "--run", run, "--n", str(n), "--offset", str(offset)]
    if lora:
        cmd += ["--lora", f"{ROOT}/data/sft/{lora}"]
    if limit:
        cmd += ["--limit", str(limit)]
    try:
        _sh(cmd)
    finally:
        data_vol.commit()

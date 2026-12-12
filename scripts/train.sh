#!/usr/bin/env bash
# Train the two LoRA runs used by the method (about one H100-hour each; peak about 23 GB of GPU memory).
#   python scripts/get_data.py --train   (first, with your own Hugging Face login and accepted licenses)
#   bash scripts/train.sh
# Writes adapters/v1/lora_ep1.pt, adapters/v1/lora_ep2.pt and adapters/v2_trval/lora_ep2.pt.
# Settings match configs/*_train_args.json: rank 32, alpha 64, lr 1e-4, 2 epochs, accumulate 8, warmup 20, seed 0.
# GPU training is not bit exact, so retrained adapters will differ slightly from the ones used in the challenge.
set -euo pipefail
cd "$(dirname "$0")/.."
DEV="${DEV:-cuda}"
ALPAMAYO_COMMIT=36aeb4c5938cbc2eb2aed33b22434773da4ab639
export NVAV_DEV="$DEV" PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/alpamayo-src/src:$PWD/rt${PYTHONPATH:+:$PYTHONPATH}"

test -f data/ood_reasoning.parquet || { echo "run: python scripts/get_data.py --train"; exit 1; }
if [ ! -d alpamayo-src/src ]; then
  git clone https://github.com/NVlabs/alpamayo1.5 alpamayo-src
  git -C alpamayo-src checkout "$ALPAMAYO_COMMIT"
fi

# Frame cache for the train and val clips (about 20 GB, stays on your disk)
( cd rt && python cache_events.py --splits train val --workers 16 --nice 0 )

# Run v1: train split. Run v2: train + val splits. Each epoch shows every event once at a random look.
test -f adapters/v1/lora_ep2.pt       || ( cd rt && python sft.py --out ../adapters/v1 --splits train --workers 12 )
test -f adapters/v2_trval/lora_ep2.pt || ( cd rt && python sft.py --out ../adapters/v2_trval --splits train,val --workers 12 )
echo "adapters ready in adapters/"

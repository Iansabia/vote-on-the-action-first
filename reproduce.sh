#!/usr/bin/env bash
# End to end: test clips -> frame cache -> 9 sampling runs -> pair scores -> submission json.
#   python scripts/get_data.py      (once, with your own Hugging Face login and accepted licenses)
#   bash scripts/train.sh           (once, makes the three LoRA adapters in adapters/)
#   bash reproduce.sh
# Every step is skipped when its output is already there, so the script can be stopped and started again.
#
# Needs: Python 3.12 with requirements.txt, one GPU with 48 GB (24 GB is tight) or an Apple silicon Mac with
# 48 GB (DEV=mps, much slower), about 40 GB of disk, network access.
# Settings: SEED (default 0), DEV (cuda or mps), OUT (name of the output file).
# LIMIT=N is a quick test only: it samples the first N events, scores their pairs, and stops before the build.
set -euo pipefail
cd "$(dirname "$0")"
SEED="${SEED:-0}"
DEV="${DEV:-cuda}"
OUT="${OUT:-rerun_seed${SEED}}"
LIMIT="${LIMIT:-0}"
if [ "$LIMIT" = "0" ]; then WANT=260; PASSES="1 2"; EXTRA=""; else WANT="$LIMIT"; PASSES="1"; EXTRA="--limit $LIMIT"; fi
ALPAMAYO_COMMIT=36aeb4c5938cbc2eb2aed33b22434773da4ab639
export NVAV_DEV="$DEV" LINGO_DEV="$DEV" SPLIT=test PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/alpamayo-src/src:$PWD/rt${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p data/runs data/submissions

test -f data/ood_reasoning_test.parquet || { echo "run: python scripts/get_data.py"; exit 1; }
test -f models/Lingo-Judge/config.json || { echo "run: python scripts/get_data.py"; exit 1; }
ls models/Alpamayo-1.5-10B/*.safetensors >/dev/null 2>&1 || { echo "run: python scripts/get_data.py"; exit 1; }
for a in v1/lora_ep1.pt v1/lora_ep2.pt v2_trval/lora_ep2.pt; do
  test -f "adapters/$a" || { echo "missing adapters/$a (run: bash scripts/train.sh)"; exit 1; }
done

# 1. NVIDIA's model code at the commit used in the challenge
if [ ! -d alpamayo-src/src ]; then
  git clone https://github.com/NVlabs/alpamayo1.5 alpamayo-src
  git -C alpamayo-src checkout "$ALPAMAYO_COMMIT"
fi

# 2. Frame and ego-motion cache for the 199 test clips (960x540 JPEG, 4 cameras). Stays on your disk.
( cd rt && python cache_events.py --splits test --workers 16 --nice 0 )

# 3. Nine sampling runs: 3 adapters x 3 looks (event start + 0, + 0.5 s, + 1.0 s), 16 samples per event.
#    Decoding defaults live in run_events.py: temperature 0.6, top_p 0.98, 80 new tokens.
RUNS=()
for pair in "sft_v1ep1:v1/lora_ep1.pt" "sft_v2:v2_trval/lora_ep2.pt" "sft_v1:v1/lora_ep2.pt"; do
  name="${pair%%:*}"; adapter="${pair##*:}"
  for off in 0 0.5 1.0; do
    run="${name}_off+${off}"; RUNS+=("$run")
    for try in $PASSES; do   # a second pass picks up any event that failed the first time
      # shellcheck disable=SC2086
      ( cd rt && python run_events.py --split test --run "$run" --n 16 --offset "$off" \
          --lora "../adapters/$adapter" --seed "$SEED" $EXTRA )
    done
    n=$(wc -l < "data/runs/$run/test.jsonl" | tr -d ' ')
    [ "$n" = "$WANT" ] || { echo "$run has $n of $WANT events"; exit 1; }
  done
done

# 4. Lingo-Judge agreement between every pair of the 144 samples of each event (5.4 million pairs)
JOINED=$(IFS=+; echo "${RUNS[*]}")
PKL="data/runs/${RUNS[0]}/test_lingo_${JOINED}.pkl"
test -f "$PKL" || ( cd rt && python pool_merge.py "${RUNS[@]}" )
if [ "$LIMIT" != "0" ]; then echo "quick test finished: $LIMIT events sampled and scored, build skipped"; exit 0; fi

# 5. Run-balanced, action-aware vote (kappa 0.5) and the six answers per event
rm -f "data/submissions/${OUT}.json"
( cd rt && python build_kfam.py "$PKL" "$OUT" )
echo "wrote data/submissions/${OUT}.json"

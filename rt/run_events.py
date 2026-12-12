"""Generate Alpamayo 1.5 CoC samples for every event of a split. Resumable.

uv run python run_events.py --split val --n 6 --run base
uv run python run_events.py --split test --n 16 --run mbr16 --stop-at 08:30

Writes ../data/runs/<run>/<split>.jsonl, one line per event:
{"key", "clip_id", "t0_us", "cluster", "samples": [...], "secs"}
"""

import argparse
import datetime as dt
import hashlib
import json
import os
import time
from pathlib import Path

import pandas as pd
import torch

from speedtest import DEV, load_model, reason, use_fast_decode
from alpamayo1_5 import helper

ROOT = Path(__file__).resolve().parent.parent


def events(split):
    if split == "test":
        df = pd.read_parquet(ROOT / "data/ood_reasoning_test.parquet").reset_index()
    else:
        df = pd.read_parquet(ROOT / "data/ood_reasoning.parquet").reset_index()
        df = df[(df.split == split) & df.events.notna()]
    out = []
    for row in df.itertuples():
        for i, e in enumerate(json.loads(row.events)):
            out.append({"key": f"{row.clip_id}_{i}", "clip_id": row.clip_id,
                        "t0_us": int(e["event_start_timestamp"]), "cluster": row.event_cluster,
                        "gt": e.get("coc")})
    return out


def event_seed(seed, run, key):
    """Seed for one event of one run. With --seed it is a stable hash of (seed, run name, event key), so every
    look and checkpoint gets its own repeatable stream. Without --seed it is the original October line."""
    if seed is None:
        return hash(key) % 2**31
    return int.from_bytes(hashlib.sha256(f"{seed}|{run}|{key}".encode()).digest()[:4], "big") % 2**31


def get_loader(split):
    """Cached loader first. Early events (t0 < 1.6 s) are fine with allow_short_history, since
    egomotion starts before the clip. Last resorts: earliest valid t0, then HF streaming."""
    try:
        from cached_loader import load_cached, valid_t0s
    except ImportError:
        return stream

    def load(clip_id, t0_us):
        try:
            return load_cached(clip_id, t0_us, split, allow_short_history=True)
        except Exception as ex:
            print(f"  cached load failed ({type(ex).__name__}: {str(ex)[:120]})", flush=True)
        try:
            v = valid_t0s(clip_id, t0_us, split)
            if v:
                print(f"  using earliest valid t0 {v[0]} instead of {t0_us}", flush=True)
                return load_cached(clip_id, v[0], split)
        except Exception:
            pass
        return stream(clip_id, t0_us)
    return load


def stream(clip_id, t0_us):
    from alpamayo1_5.load_physical_aiavdataset import load_physical_aiavdataset
    return load_physical_aiavdataset(clip_id, t0_us=t0_us)


def past(stop_at):
    if not stop_at:
        return False
    hh, mm = map(int, stop_at.split(":"))
    now = dt.datetime.now()
    return now.hour * 60 + now.minute >= hh * 60 + mm and now.hour < 13


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--run", required=True)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--offset", type=float, default=0.0, help="t0 = event start + offset s")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.98)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stop-at", default="", help="HH:MM local; exit cleanly (morning only)")
    ap.add_argument("--lora", default="", help="fine-tuned LoRA weights (sft.py) to load")
    ap.add_argument("--seed", type=int, default=None,
                    help="fixed base seed (added 12/3 for the verification package). Without it the October "
                         "behaviour is kept: Python's per-process hash of the event key, which is not repeatable")
    a = ap.parse_args()

    out_dir = ROOT / "data/runs" / a.run
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{a.split}.jsonl"
    done = set()
    if out_path.exists():
        done = {json.loads(l)["key"] for l in out_path.open()}
    todo = [e for e in events(a.split) if e["key"] not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(done)} done, {len(todo)} to go", flush=True)
    if not todo:
        return
    if past(a.stop_at):
        print("inside the class-time window, not starting", flush=True)
        return
    (out_dir / "args.json").write_text(json.dumps(vars(a)))

    model = load_model()
    if a.lora:
        from lora import load_lora
        load_lora(model, a.lora)
    use_fast_decode(model)
    processor = helper.get_processor(model.tokenizer)
    load = get_loader(a.split)
    t_start = time.time()
    with out_path.open("a") as f:
        for i, e in enumerate(todo):
            if past(a.stop_at):
                print("stop time reached, exiting", flush=True)
                break
            t = time.time()
            try:
                data = load(e["clip_id"], e["t0_us"] + int(a.offset * 1e6))
                t_load = time.time() - t
                torch.manual_seed(event_seed(a.seed, a.run, e["key"]))
                cots, n_in, _ = reason(model, processor, data, n=a.n,
                                       temperature=a.temperature, top_p=a.top_p)
                samples = [str(c) for c in cots]
            except Exception as ex:  # keep going, record the failure
                print(f"FAIL {e['key']}: {type(ex).__name__}: {ex}"[:300], flush=True)
                continue
            rec = {k: e[k] for k in ("key", "clip_id", "t0_us", "cluster")}
            rec.update(samples=samples, secs=round(time.time() - t, 1), load_secs=round(t_load, 1),
                       prompt_tokens=n_in)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            el = time.time() - t_start
            print(f"[{i + 1}/{len(todo)}] {rec['secs']}s (load {rec['load_secs']}s)  eta {el / (i + 1) * (len(todo) - i - 1) / 60:.0f} min"
                  f" | {samples[0][:90]}", flush=True)
            if DEV == "mps":
                torch.mps.empty_cache()  # hand cached GPU memory back to macOS


if __name__ == "__main__":
    main()

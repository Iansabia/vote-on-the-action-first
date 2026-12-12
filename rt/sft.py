"""LoRA fine-tuning (SFT) of Alpamayo 1.5 on the challenge's chain-of-causation labels.
Per epoch every training event is shown once, from one randomly chosen look (t0 = event start + an
offset from --looks), and the model learns to write NVIDIA's label after <|cot_start|>, then
<|cot_end|>. Only the label tokens count in the loss. LoRA sits on the language model (lora.py).

  NVAV_DEV=cuda python sft.py --out ../data/sft/v1                       (rented GPU, Modal)
  NVAV_DEV=cuda python sft.py --out ../data/sft/smoke --limit 24 --epochs 1 --val 8   (smoke test)
Writes <out>/args.json, log.jsonl (train/val loss), lora_ep<N>.pt (adapters only, ~350 MB)."""
import argparse
import collections
import copy
import itertools
import json
import math
import multiprocessing as mp
import random
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F

from alpamayo1_5 import helper
from alpamayo1_5.models import alpamayo1_5 as am
from cached_loader import load_cached
from lora import add_lora, lora_params, save_lora
from run_events import events
from speedtest import DEV, gpu_gb, load_model


def prepare(processor, tok, end_id, ev, split, look):
    """CPU side, runs in a background thread: frames from the cache, chat template, target ids."""
    data = load_cached(ev["clip_id"], ev["t0_us"] + int(look * 1e6), split, pad_future=True)
    msgs = helper.create_message(frames=data["image_frames"].flatten(0, 1),
                                 camera_indices=data["camera_indices"])
    inp = dict(processor.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False,
                                             continue_final_message=True, return_dict=True,
                                             return_tensors="pt"))
    ids = inp.pop("input_ids")
    inp.pop("attention_mask")
    hist = {"ego_history_xyz": data["ego_history_xyz"], "ego_history_rot": data["ego_history_rot"]}
    tgt = tok(ev["gt"].strip(), add_special_tokens=False).input_ids + [end_id]
    return ids, hist, inp, tgt


def loss_of(model, ids, hist, inp, tgt):
    """Mean cross-entropy of the label tokens given the video prompt (teacher forcing)."""
    ids = model.fuse_traj_tokens(ids.to(DEV), helper.to_device(hist, DEV))
    t = torch.tensor([tgt], device=DEV)
    full = torch.cat([ids, t], 1)
    model.vlm.model.rope_deltas = None
    out = model.vlm(input_ids=full, attention_mask=torch.ones_like(full), use_cache=False,
                    logits_to_keep=len(tgt) + 1, **helper.to_device(inp, DEV))
    return F.cross_entropy(out.logits[0, :len(tgt)].float(), t[0])


_P = {}  # processor + end id for forked prep workers (they inherit it, nothing is pickled)
PREP = {"workers": 12, "procs": False}  # set from the command line in main()


def _prep_job(job, processor=None, end_id=None):
    ev, split, look = job
    p = processor if processor is not None else _P["processor"]
    end_id = end_id if end_id is not None else _P["end_id"]
    try:
        return ev, look, prepare(p, p.tokenizer, end_id, ev, split, look)
    except Exception as ex:  # a broken clip should not stop training
        return ev, look, ex


def feeder(jobs, processor, tok, end_id):
    """Yield prepared examples in order. One core needs ~4.5 s per example (smoke run), which starved
    the GPU, so the prep runs on several threads (each with its own processor copy, since fast
    tokenizers can't be shared) or forked processes, up to 2 x workers examples ahead."""
    w = PREP["workers"]
    if PREP["procs"]:
        _P.update(processor=processor, end_id=end_id)
        pool, fn = ProcessPoolExecutor(w, mp_context=mp.get_context("fork")), _prep_job
    else:
        local = threading.local()

        def fn(job):
            if not hasattr(local, "p"):
                local.p = copy.deepcopy(processor)
            return _prep_job(job, local.p, end_id)
        pool = ThreadPoolExecutor(w)
    with pool:
        todo = iter(jobs)
        live = collections.deque(pool.submit(fn, j) for j in itertools.islice(todo, 2 * w))
        while live:
            item = live.popleft().result()
            for j in itertools.islice(todo, 1):
                live.append(pool.submit(fn, j))
            yield item


@torch.no_grad()
def val_loss(model, processor, tok, end_id, vals):
    model.eval()
    losses = []
    for ev, look, x in feeder([(e, "val", 0.5) for e in vals], processor, tok, end_id):
        if not isinstance(x, Exception):
            losses.append(float(loss_of(model, *x)))
    model.vlm.train()
    return sum(losses) / max(1, len(losses))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", default="train", help="train, or train,val for the final model")
    ap.add_argument("--looks", default="0,0.5,1.0", help="t0 offsets (s) to sample from")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=64)
    ap.add_argument("--accum", type=int, default=8, help="examples per optimizer step")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--val", type=int, default=100, help="val events for the loss check (0 = none)")
    ap.add_argument("--limit", type=int, default=0, help="train on the first N events (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=12, help="parallel example prep")
    ap.add_argument("--procs", action="store_true", help="prep in forked processes, not threads")
    a = ap.parse_args()
    PREP.update(workers=a.workers, procs=a.procs)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a)))
    log = (out / "log.jsonl").open("a")
    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)

    train = [(e, s) for s in a.splits.split(",") for e in events(s) if e.get("gt")]
    if a.limit:
        train = train[: a.limit]
    vals = [e for e in events("val") if e.get("gt")][: a.val] if "val" not in a.splits else []
    looks = [float(x) for x in a.looks.split(",")]
    steps_total = math.ceil(len(train) / a.accum) * a.epochs
    print(f"{len(train)} training events x {a.epochs} epochs, {steps_total} optimizer steps, "
          f"looks {looks}, {len(vals)} val events", flush=True)

    model = load_model()
    n = add_lora(model, r=a.rank, alpha=a.alpha)
    params = lora_params(model)
    print(f"LoRA on {n} layers, {sum(p.numel() for p in params) / 1e6:.1f}M trainable parameters, "
          f"{gpu_gb():.1f} GB on {DEV}", flush=True)
    model.vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.vlm.train()
    processor = helper.get_processor(model.tokenizer)
    tok = model.tokenizer
    end_id = tok.convert_tokens_to_ids(am.to_special_token("cot_end"))
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup) * (
        0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, steps_total))))))

    if vals:
        v0 = val_loss(model, processor, tok, end_id, vals)
        print(f"val loss before training: {v0:.3f}", flush=True)
        log.write(json.dumps({"epoch": 0, "val_loss": v0}) + "\n")
        log.flush()
    step, t0 = 0, time.time()
    for ep in range(1, a.epochs + 1):
        order = train[:]
        rng.shuffle(order)
        jobs = [(e, s, rng.choice(looks)) for e, s in order]
        run, k, seen = 0.0, 0, 0
        opt.zero_grad(set_to_none=True)
        for ev, look, x in feeder(jobs, processor, tok, end_id):
            seen += 1
            if isinstance(x, Exception):
                print(f"skip {ev['key']}: {type(x).__name__}: {str(x)[:120]}", flush=True)
                continue
            loss = loss_of(model, *x)
            if not torch.isfinite(loss):
                print(f"non-finite loss on {ev['key']}, skipped", flush=True)
                continue
            (loss / a.accum).backward()
            run += float(loss)
            k += 1
            if k % a.accum == 0 or seen == len(jobs):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
            if k % 40 == 0:
                el = time.time() - t0
                done = (ep - 1) * len(jobs) + seen
                eta = el / done * (a.epochs * len(jobs) - done) / 60
                print(f"ep {ep} {seen}/{len(jobs)} loss {run / 40:.3f} lr {sched.get_last_lr()[0]:.2e} "
                      f"{el / done:.2f}s/ex eta {eta:.0f} min | {gpu_gb():.1f} GB", flush=True)
                log.write(json.dumps({"epoch": ep, "seen": seen, "step": step, "loss": run / 40}) + "\n")
                log.flush()
                run = 0.0
        save_lora(model, out / f"lora_ep{ep}.pt", extra={"epoch": ep, "step": step, "args": vars(a)})
        if vals:
            v = val_loss(model, processor, tok, end_id, vals)
            print(f"epoch {ep} done: val loss {v:.3f} | saved lora_ep{ep}.pt", flush=True)
            log.write(json.dumps({"epoch": ep, "val_loss": v}) + "\n")
            log.flush()
    print(f"finished in {(time.time() - t0) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()

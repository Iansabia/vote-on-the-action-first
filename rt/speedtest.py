"""Time Alpamayo 1.5 reasoning (CoC text only) on Apple silicon (MPS).

Usage: uv run python speedtest.py [--real CLIP_ID T0_US] [--samples 6]
Without --real it uses stand-in frames (only for timing, the text is meaningless).
"""

import argparse
import copy
import time

import torch
from transformers import AttentionInterface, LogitsProcessorList, StoppingCriteriaList
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

from alpamayo1_5 import helper
from alpamayo1_5.models import alpamayo1_5 as am
from alpamayo1_5.models.token_utils import extract_text_tokens

import os

MODEL_DIR = os.environ.get("NVAV_MODEL", "../models/Alpamayo-1.5-10B")
PROFILE = bool(os.environ.get("PROFILE"))
DEV = os.environ.get("NVAV_DEV", "mps")  # "cuda" on rented GPUs


def sync():
    (torch.cuda.synchronize if DEV == "cuda" else torch.mps.synchronize)()


def gpu_gb():
    return (torch.cuda.memory_allocated() if DEV == "cuda" else torch.mps.current_allocated_memory()) / 1e9


def gqa_sdpa(module, query, key, value, attention_mask, dropout=0.0, scaling=None,
             is_causal=None, **kwargs):
    """Decode fast path for grouped-query attention. On MPS, HF copies K/V out to every
    query head (repeat_kv) on every step. With one query position, regroup the 32 query
    heads as 8 kv-heads x 4 'positions' instead: same math, no copies."""
    B, H, q_len, D = query.shape
    KV = key.shape[1]
    if q_len == 1 and KV != H:
        q = query.reshape(B, KV, H // KV, D)  # head h = kv * g + j, same layout as repeat_kv
        m = None if attention_mask is None else attention_mask[:, :, :, : key.shape[-2]]
        out = torch.nn.functional.scaled_dot_product_attention(q, key, value, attn_mask=m,
                                                               scale=scaling)
        return out.reshape(B, H, 1, D).transpose(1, 2).contiguous(), None
    return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout,
                                  scaling=scaling, is_causal=is_causal, **kwargs)


AttentionInterface.register("gqa_sdpa", gqa_sdpa)
AttentionMaskInterface.register("gqa_sdpa", sdpa_mask)


def use_fast_decode(model, on=True):
    model.vlm.config.text_config._attn_implementation = "gqa_sdpa" if on else "sdpa"


def load_model():
    cfg = am.Alpamayo1_5.config_class.from_pretrained(MODEL_DIR)
    cfg.attn_implementation = "sdpa"
    t = time.time()
    # load straight onto the GPU (no second copy in CPU RAM; that copy caused 50+ GB of swap)
    model = am.Alpamayo1_5.from_pretrained(
        MODEL_DIR, config=cfg, dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": DEV}, low_cpu_mem_usage=True,
    ).eval()
    dtypes = {str(p.dtype) for p in model.parameters()}
    print(f"load: {time.time() - t:.1f}s | dtypes {dtypes} | "
          f"{DEV} {gpu_gb():.1f} GB", flush=True)
    return model


def fake_inputs():
    frames = torch.randint(0, 255, (4, 4, 3, 1080, 1920), dtype=torch.uint8)
    hist_xyz = torch.zeros(1, 1, 16, 3)
    hist_xyz[..., 0] = torch.linspace(-15, 0, 16)  # driving straight ~10 m/s
    hist_rot = torch.eye(3).expand(1, 1, 16, 3, 3).clone()
    return {
        "image_frames": frames,
        "camera_indices": torch.tensor([0, 1, 2, 6]),
        "ego_history_xyz": hist_xyz,
        "ego_history_rot": hist_rot,
    }


@torch.inference_mode()
def reason(model, processor, data, n=6, max_len=80, temperature=0.6, top_p=0.98):
    msgs = helper.create_message(
        frames=data["image_frames"].flatten(0, 1), camera_indices=data["camera_indices"]
    )
    inputs = processor.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=False, continue_final_message=True,
        return_dict=True, return_tensors="pt",
    )
    inputs = helper.to_device(dict(inputs), DEV)
    input_ids = inputs.pop("input_ids")
    hist = helper.to_device(
        {"ego_history_xyz": data["ego_history_xyz"], "ego_history_rot": data["ego_history_rot"]}, DEV
    )
    input_ids = model.fuse_traj_tokens(input_ids, hist)
    mask = inputs.pop("attention_mask")
    tok = model.tokenizer
    L = input_ids.shape[1]

    # 1) read the prompt (16 images) ONCE at batch 1.
    #    generate(num_return_sequences=n) copies the whole prompt n times (OOM, n x slower),
    #    and HF generate with a reused cache gave NaNs on MPS, so we sample by hand.
    model.vlm.model.rope_deltas = None
    out = model.vlm(input_ids=input_ids, attention_mask=mask, use_cache=True, logits_to_keep=1,
                    **inputs)
    base, first_logits = out.past_key_values, out.logits[:, -1].float()
    sync()

    # 2) sample. MPS sometimes returns NaN rows in the first batched decode of a run (flaky
    #    driver bug), so: check every step, retry from a clean copy, then fall back to batch 1.
    rows = None
    for attempt in range(2):
        rows = _sample(model, base, first_logits, L, n, max_len, temperature, top_p)
        if rows is not None:
            break
        print(f"  [nan] batched decode attempt {attempt + 1} hit NaN, retrying", flush=True)
    if rows is None:
        print("  [nan] falling back to batch-1 decoding", flush=True)
        rows = []
        for _ in range(n):
            r = _sample(model, base, first_logits, L, 1, max_len, temperature, top_p)
            rows += r if r is not None else [[]]
    end_id = tok.convert_tokens_to_ids(am.to_special_token("cot_end"))
    cots = []
    for row in rows:
        row = [t for t in row if t != tok.pad_token_id]
        if end_id in row:
            row = row[: row.index(end_id)]
        cots.append(tok.decode(row, skip_special_tokens=True).strip())
    return cots, L, max((len(r) for r in rows), default=0)


def _sample(model, base, first_logits, L, n, max_len, temperature, top_p):
    """Nucleus sampling (NVIDIA settings: T=0.6, top_p=0.98, traj tokens masked) of n rows that
    share the prompt cache `base` (left untouched). Returns token lists, or None on NaN."""
    tok = model.tokenizer
    cache = copy.deepcopy(base)
    for layer in cache.layers:
        layer.keys = layer.keys.expand(n, -1, -1, -1).contiguous()
        layer.values = layer.values.expand(n, -1, -1, -1).contiguous()
    sync()
    logits = first_logits.repeat(n, 1)
    end_id = tok.convert_tokens_to_ids(am.to_special_token("cot_end"))
    pad_id = tok.pad_token_id
    lo = model.config.traj_token_start_idx
    hi = lo + model.config.traj_vocab_size
    done = torch.zeros(n, dtype=torch.bool)
    steps = []
    prof = {"fwd": 0.0, "cpu": 0.0}
    for step in range(max_len):
        t_c = time.time()
        lg = logits.cpu()  # sample on CPU (MPS sort/multinomial on a 155K vocab is unreliable)
        if not torch.isfinite(lg[~done]).all():
            return None
        lg[:, lo:hi] = float("-inf")
        probs = torch.softmax(lg.nan_to_num(float("-inf")) / temperature, dim=-1)
        probs[done] = 0
        probs[done, pad_id] = 1
        sp, si = probs.sort(dim=-1, descending=True)
        sp[(sp.cumsum(-1) - sp) > top_p] = 0
        nxt = si.gather(-1, torch.multinomial(sp / sp.sum(-1, keepdim=True), 1))  # (n, 1) cpu
        nxt[done, 0] = pad_id
        steps.append(nxt)
        done |= nxt[:, 0] == end_id
        prof["cpu"] += time.time() - t_c
        if bool(done.all()):
            break
        t_f = time.time()
        o = model.vlm(input_ids=nxt.to(DEV), past_key_values=cache,
                      cache_position=torch.tensor([L + step], device=DEV), use_cache=True)
        logits = o.logits[:, -1].float()
        if PROFILE:
            sync()
        prof["fwd"] += time.time() - t_f
    if PROFILE:
        k = len(steps)
        print(f"  decode {k} steps: fwd {prof['fwd'] / k * 1000:.0f} ms/step, "
              f"cpu sampling {prof['cpu'] / k * 1000:.0f} ms/step (n={n})", flush=True)
    del cache
    return torch.cat(steps, 1).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", nargs=2, metavar=("CLIP_ID", "T0_US"))
    ap.add_argument("--samples", type=int, default=6)
    a = ap.parse_args()

    model = load_model()
    processor = helper.get_processor(model.tokenizer)
    if a.real:
        from alpamayo1_5.load_physical_aiavdataset import load_physical_aiavdataset
        t = time.time()
        data = load_physical_aiavdataset(a.real[0], t0_us=int(a.real[1]))
        print(f"data: {time.time() - t:.1f}s")
    else:
        data = fake_inputs()

    for run in range(2):  # run 0 = warmup (MPS kernel compile)
        torch.manual_seed(run)
        t = time.time()
        cots, n_in, n_out = reason(model, processor, data, n=a.samples)
        sync()
        dt = time.time() - t
        print(f"run {run}: {dt:.1f}s for {a.samples} samples | prompt {n_in} tok, gen {n_out} tok "
              f"| {dt / a.samples:.1f}s/sample | mem {gpu_gb():.1f} GB")
    for i, c in enumerate(cots):
        print(f"[{i}] {c}")


if __name__ == "__main__":
    main()

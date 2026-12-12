"""Local judges + helpers for picking the first rollout.

The submitted pipeline uses only `lingo()`: wayveai/Lingo-Judge scores how well one answer matches
another, and pool_merge.py calls it on every pair of candidates. The embedding helpers below
(Qwen3-Embedding-0.6B cosine similarity) were an early stand-in, kept for the local experiments.
"""

import functools
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

EMB_NAME = "Qwen/Qwen3-Embedding-0.6B"


@functools.lru_cache(maxsize=1)
def _model():
    tok = AutoTokenizer.from_pretrained(EMB_NAME, padding_side="left")
    model = AutoModel.from_pretrained(EMB_NAME, dtype=torch.float32).eval()
    return tok, model


@torch.inference_mode()
def embed(texts, batch=64):
    tok, model = _model()
    out = []
    for i in range(0, len(texts), batch):
        enc = tok(list(texts[i:i + batch]), padding=True, truncation=True, max_length=128,
                  return_tensors="pt")
        h = model(**enc).last_hidden_state[:, -1]  # last-token pooling (left padded)
        out.append(F.normalize(h, dim=-1))
    return torch.cat(out).numpy()


LINGO_DIR = str(__import__("pathlib").Path(__file__).resolve().parent.parent / "models/Lingo-Judge")
LINGO_Q = "What is the reasoning process of driving?"  # same prompt as NVIDIA's RL grader
LINGO_DEV = __import__("os").environ.get("LINGO_DEV", "cpu")  # "mps" is ~4x faster for big batches


@functools.lru_cache(maxsize=1)
def _lingo():
    from transformers import AutoModelForSequenceClassification
    tok = AutoTokenizer.from_pretrained(LINGO_DIR, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(LINGO_DIR).eval().to(LINGO_DEV)
    return tok, model


@torch.inference_mode()
def lingo(preds, refs, batch=128):
    """Lingo-Judge P(pred matches ref), the grader NVIDIA uses in alpamayo-recipes."""
    tok, model = _lingo()
    texts = [f"{tok.cls_token}\nQuestion: {LINGO_Q}\nAnswer: {r}\nStudent: {p}"
             for p, r in zip(preds, refs)]
    out = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], padding=True, truncation=True, max_length=256,
                  return_tensors="pt")
        out.append(torch.sigmoid(model(**enc.to(LINGO_DEV)).logits.squeeze(-1).float()).cpu())
    return torch.cat(out).numpy()


def mbr_order(samples):
    """Minimum-Bayes-risk order: sample i's utility = mean Lingo score of i against every
    other sample used as a pseudo-reference. Highest expected judge score first."""
    n = len(samples)
    if n < 3:
        return list(range(n))
    pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
    s = lingo([samples[i] for i, _ in pairs], [samples[j] for _, j in pairs])
    u = np.zeros(n)
    for (i, _), v in zip(pairs, s):
        u[i] += v
    return list(np.argsort(-u))


def medoid_order(samples):
    """Indices of samples sorted by mean similarity to the others (most central first)."""
    if len(samples) < 3:
        return list(range(len(samples)))
    e = embed(samples)
    s = e @ e.T
    np.fill_diagonal(s, np.nan)
    return list(np.argsort(-np.nanmean(s, axis=1)))


def score(preds, gts, judge="lingo"):
    """preds: {key: [6 strings]}, gts: {key: gt string}. Returns top1/topk/avgk proxies.
    judge="lingo" (NVIDIA's public grader, closest to AlpaJudge) or "emb" (cosine)."""
    keys = [k for k in gts if k in preds]
    top1, topk, avgk = [], [], []
    if judge == "lingo":
        flat_p = [p for k in keys for p in preds[k]]
        flat_r = [gts[k] for k in keys for _ in preds[k]]
        s_all = lingo(flat_p, flat_r)
        i = 0
        for k in keys:
            s = s_all[i:i + len(preds[k])]; i += len(preds[k])
            top1.append(s[0]); topk.append(s.max()); avgk.append(s.mean())
    else:
        g = embed([gts[k] for k in keys])
        for gi, k in zip(g, keys):
            s = embed(preds[k]) @ gi
            top1.append(s[0]); topk.append(s.max()); avgk.append(s.mean())
    return {"n": len(keys), "top1": float(np.mean(top1)), "topk": float(np.mean(topk)),
            "avgk": float(np.mean(avgk)), "per": dict(zip(keys, map(float, top1)))}


def test_weighted(per, meta):
    """Mean of per-event top1 scores, reweighted so val clusters count as often as they do in
    test (test is 61% work zones vs 48% in val)."""
    import pandas as pd
    t = pd.read_parquet(Path(__file__).resolve().parent.parent / "data/ood_reasoning_test.parquet")
    w = t.reset_index().groupby("event_cluster").events.apply(
        lambda s: sum(len(json.loads(x)) for x in s.dropna())).to_dict()
    by = {}
    for k, v in per.items():
        by.setdefault(meta[k]["cluster"], []).append(v)
    tot = sum(w.get(c, 0) for c in by)
    return float(sum(w.get(c, 0) * np.mean(v) for c, v in by.items()) / tot)


def load_val_gt(path="../data/ood_reasoning.parquet"):
    import pandas as pd
    r = pd.read_parquet(path).reset_index()
    r = r[(r.split == "val") & r.events.notna()]
    gts, meta = {}, {}
    for row in r.itertuples():
        for i, e in enumerate(json.loads(row.events)):
            k = f"{row.clip_id}_{i}"
            gts[k] = e["coc"]
            meta[k] = {"clip_id": row.clip_id, "t0_us": int(e["event_start_timestamp"]),
                       "cluster": row.event_cluster}
    return gts, meta


if __name__ == "__main__":
    # sanity: GT vs itself should be 1.0, GT vs a random other GT much lower
    gts, _ = load_val_gt()
    ks = list(gts)[:200]
    rng = np.random.default_rng(0)
    shuf = rng.permutation(ks)
    by_cluster = {}
    _, meta = load_val_gt()
    for k in ks:
        by_cluster.setdefault(meta[k]["cluster"], []).append(k)
    same_cl = {k: gts[rng.choice([j for j in by_cluster[meta[k]["cluster"]] if j != k] or [k])]
               for k in ks}
    for judge in ("lingo", "emb"):
        same = score({k: [gts[k]] * 6 for k in ks}, {k: gts[k] for k in ks}, judge)
        other = score({k: [gts[j]] * 6 for k, j in zip(ks, shuf)}, {k: gts[k] for k in ks}, judge)
        cl = score({k: [same_cl[k]] * 6 for k in ks}, {k: gts[k] for k in ks}, judge)
        print(f"{judge}: self {same['top1']:.3f} | random other {other['top1']:.3f} | "
              f"other event, same cluster {cl['top1']:.3f}")

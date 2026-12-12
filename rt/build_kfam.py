"""Run-balanced action-aware vote ("K05") for pools that mix training runs. This is the rule behind the published file.
Only two independent training runs exist (v1: epoch 1, epoch 2, raft2; v2), plus the base model. Plain K05 on a
pool with two v1 checkpoints gives the v1 run twice v2's votes. Here every family gets the same total weight in
both terms of the K05 utility:
  u_i  = sum_j w_j log(M_ij + 1e-6) / sum_j w_j           over j != i, w_j = 1 / (size of j's family)
  K    = argmax over candidates of u_i + kappa x (sum_j w_j [ac(j) == ac(i)] / sum_j w_j)
--cand limits which families may give the first answer (all samples still vote). Answers 2-6 as build_kmbr.py.
Self-check: with one family for everything this must equal build_kmbr.build exactly. CPU; prints counts only.
  python build_kfam.py <test_lingo.pkl> <out_name> [--kappa 0.5] [--cand v1,v2] [--ref <file>.json]
Families: sft_v1ep1 / sft_v1 / sft_raft2 -> v1, sft_v2* -> v2 (sft_v2ep1 too), sft_v3* -> v3, non-sft runs -> base."""
import argparse
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from build_kmbr import ac, build as build_k, dedupe, norm
from filecheck import check_file

ROOT = Path(__file__).resolve().parent.parent


def family(src):
    run = src.rsplit("_off", 1)[0]
    if not run.startswith("sft_"):
        return "base"
    for f in ("v2", "v3", "v4", "v5", "r1", "lc"):  # each new run gets its own family; raft2/ep1/ep2 stay v1
        if run.startswith(f"sft_{f}"):
            return f
    return "v1"


def build(d, keys, kappa, cand=None, fam=family):
    sub = {}
    for k in keys:
        M, ss = np.asarray(d[k]["M"]), d[k]["samples"]
        fs = np.array([fam(s) for s in d[k]["src"]])
        size = Counter(fs)
        w = np.array([1.0 / size[f] for f in fs])
        W = (~np.eye(len(ss), dtype=bool)) * w[None, :]
        u = (np.log(M + 1e-6) * W).sum(1) / W.sum(1)
        base = np.argsort(-u, kind="stable")
        if kappa:
            a = np.array([ac(s) for s in ss])
            sh = ((a[:, None] == a[None, :]) * W).sum(1) / W.sum(1)
            ok = np.ones(len(ss), bool) if cand is None else np.isin(fs, cand)
            ik = next(i for i in np.argsort(-(u + kappa * sh), kind="stable") if ok[i] and norm(ss[i]))
            base = [ik] + [i for i in base if i != ik]
        out = dedupe(ss, base)
        while len(out) < 6:
            out.append(out[len(out) % len(out)])
        sub[k] = out[:6]
    return sub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pkl")
    ap.add_argument("name")
    ap.add_argument("--kappa", type=float, default=0.5)
    ap.add_argument("--cand", default="", help="comma list of families allowed as the first answer (default all)")
    ap.add_argument("--ref", help="file to count first-answer flips against")
    a = ap.parse_args()

    out = ROOT / f"data/submissions/{a.name}.json"
    assert not out.exists(), f"{out.name} exists; not overwriting"
    t = pd.read_parquet(ROOT / "data/ood_reasoning_test.parquet").reset_index()
    keys = [f"{row.clip_id}_{i}" for row in t.itertuples() for i, _ in enumerate(json.loads(row.events))]
    pkl = Path(a.pkl) if Path(a.pkl).is_absolute() else ROOT / a.pkl
    d = pickle.load(open(pkl, "rb"))
    assert not set(keys) - set(d), f"{len(set(keys) - set(d))} test keys missing from the cache"

    one = build(d, keys, a.kappa, fam=lambda s: "all")
    plain = build_k(d, keys, a.kappa)
    bad = sum(one[k] != plain[k] for k in keys)
    print(f"self-check, one family vs build_kmbr K: {bad} events differ (must be 0)")
    assert bad == 0
    sizes = Counter(family(s) for s in d[keys[0]]["src"])
    print("families in pool (first event):", dict(sizes))

    cand = [c for c in a.cand.split(",") if c] or None
    sub = build(d, keys, a.kappa, cand)
    assert len(sub) == 260 and all(len(v) == 6 and all(x.strip() for x in v) for v in sub.values())
    fl = sum(sub[k][0] != plain[k][0] for k in keys)
    fa = sum(ac(sub[k][0]) != ac(plain[k][0]) for k in keys)
    print(f"vs plain K{a.kappa} on the same pool: first-answer flips {fl}/260 (coarse action changed on {fa})")
    if a.ref:
        ref = json.load(open(ROOT / a.ref))
        fl = sum(sub[k][0] != ref[k][0] for k in keys)
        fa = sum(ac(sub[k][0]) != ac(ref[k][0]) for k in keys)
        print(f"vs {Path(a.ref).name}: first-answer flips {fl}/260 (coarse action changed on {fa})")
    src = Counter()
    for k in keys:
        hit = {family(s) for t_, s in zip(d[k]["samples"], d[k]["src"]) if t_ == sub[k][0]}
        src["+".join(sorted(hit))] += 1
    print("first answer's text appears in families:", dict(src))
    json.dump(sub, open(out, "w"), indent=1)
    print(f"wrote {out}")
    check_file(out, 1)


if __name__ == "__main__":
    main()

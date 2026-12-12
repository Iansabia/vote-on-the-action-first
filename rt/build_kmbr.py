"""Build a Track 1 submission whose FIRST answer is picked by action-aware MBR. CPU, no model; prints counts only (never label or sample text).
  u_i   = mean_j log M_ij over the other samples (log-consensus, same as build_from_cache.py mbr_log)
  K     = argmax of u_i + kappa x share of the other samples with my coarse action (content_parse "ac",
          unparsed -> "none"; same rule as build_t2.py K05)
Answers: dedupe([K] + log-consensus order), so answers 2-6 keep the mbr_log order and the old first answer
moves to slot 2. Padding to 6 as in build_from_cache.py. Every test key must be in the cache: the n16 fallback
of build_from_cache.py needs the Lingo model, so a missing key is an error here.
Checks: kappa 0 rebuilt in memory must equal --ref on every answer (mismatches printed as counts), then
filecheck.check_file (offline: all 260 keys, 6 non-empty rollouts each). Never overwrites an existing file.
python build_kmbr.py <test_lingo.pkl> <out_name> [kappa=0.5] [--ref data/submissions/<mbr_log>.json]"""
import argparse
import json
import pickle
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from content_parse import parse
from filecheck import check_file

ROOT = Path(__file__).resolve().parent.parent


def norm(s):  # select_rollouts.norm (copied: importing select_rollouts pulls in torch via judge.py)
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def dedupe(samples, order):  # select_rollouts.dedupe (copied for the same reason)
    seen, out = set(), []
    for i in order:
        k = norm(samples[i])
        if k and k not in seen:
            seen.add(k)
            out.append(samples[i])
    return out


def ac(s):
    return parse(s)["ac"] or "none"


def build(d, keys, kappa):
    sub = {}
    for k in keys:
        M, ss = d[k]["M"], d[k]["samples"]
        W = ~np.eye(len(ss), dtype=bool)
        u = (np.log(M + 1e-6) * W).sum(1) / W.sum(1)  # same expression and dtype as build_from_cache.py
        base = np.argsort(-u, kind="stable")
        if kappa:
            a = np.array([ac(s) for s in ss])
            sh = ((a[:, None] == a[None, :]).sum(1) - 1) / (len(ss) - 1)
            ik = next(i for i in np.argsort(-(u + kappa * sh), kind="stable") if norm(ss[i]))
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
    ap.add_argument("kappa", nargs="?", type=float, default=0.5)
    ap.add_argument("--ref", help="existing mbr_log file built from the same cache (kappa-0 check + flips)")
    args = ap.parse_args()

    out = ROOT / f"data/submissions/{args.name}.json"
    assert not out.exists(), f"{out.name} exists; not overwriting"
    t = pd.read_parquet(ROOT / "data/ood_reasoning_test.parquet").reset_index()
    keys = [f"{row.clip_id}_{i}" for row in t.itertuples() for i, _ in enumerate(json.loads(row.events))]
    d = pickle.load(open(ROOT / args.pkl, "rb"))
    assert not set(keys) - set(d), f"{len(set(keys) - set(d))} test keys missing from the cache"

    sub = build(d, keys, args.kappa)
    assert len(sub) == 260 and all(len(v) == 6 and all(x.strip() for x in v) for v in sub.values())
    if args.ref:
        ref = json.load(open(ROOT / args.ref))
        k0 = build(d, keys, 0.0)
        n_first = sum(k0[k][0] != ref[k][0] for k in keys)
        n_any = sum(k0[k] != ref[k] for k in keys)
        print(f"kappa-0 rebuild vs {Path(args.ref).name}: first-answer mismatches {n_first}/260, "
              f"events with any answer different {n_any}/260")
        fl = sum(sub[k][0] != ref[k][0] for k in keys)
        fa = sum(ac(sub[k][0]) != ac(ref[k][0]) for k in keys)
        same_set = sum(set(map(norm, sub[k])) == set(map(norm, ref[k])) for k in keys)
        print(f"kappa {args.kappa}: first-answer flips vs ref {fl}/260 (coarse action changed on {fa}); "
              f"same 6-answer set on {same_set}/260")
        before, after = Counter(ac(ref[k][0]) for k in keys), Counter(ac(sub[k][0]) for k in keys)
        print("first-answer coarse action  before -> after")
        for c in sorted(set(before) | set(after), key=lambda c: -before[c]):
            print(f"  {c:10s} {before[c]:4d} -> {after[c]:4d}")
    json.dump(sub, open(out, "w"), indent=1)
    print(f"wrote {out}")
    check_file(out, 1)


if __name__ == "__main__":
    main()

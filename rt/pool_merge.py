"""Build a test Lingo cache for any mix of runs from the caches that already exist, scoring only the sample pairs
no cache has yet (10/24: mixing models is what helps on test, so we try several mixes). Prints counts only.
  SPLIT=test LINGO_DEV=mps nice -n 10 .venv/bin/python pool_merge.py <run> [more runs...] [--dry]
--dry: only count the pairs that would need scoring. Output: data/runs/<run1>/test_lingo_<runs joined by +>.pkl
(over 230 characters: <run1>+<n>more_<md5 of the joined names, 8 chars>; the "saved" line names it)"""
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
dry = "--dry" in sys.argv
runs = [r for r in sys.argv[1:] if r != "--dry"]
split = os.environ.get("SPLIT", "test")
pools = {}
for run in runs:
    for r in map(json.loads, open(ROOT / f"data/runs/{run}/{split}.jsonl")):
        pools.setdefault(r["key"], {})[run] = [s for s in r["samples"] if s.strip()]
keys = [k for k in pools if all(r in pools[k] for r in runs)]

# known[k][(a, b)] = Lingo(pred=a, ref=b), with a and b as (run, sample index in that run)
known = {k: {} for k in keys}
for p in sorted((ROOT / "data/runs").glob(f"*/{split}_lingo_*.pkl")):
    d = pickle.load(open(p, "rb"))
    for k in keys:
        if k not in d or not set(d[k]["src"]) & set(runs):
            continue
        r = d[k]
        seen, ids = {}, []
        for s, src in zip(r["samples"], r["src"]):
            j = seen.get(src, 0)
            seen[src] = j + 1
            ok = src in pools[k] and j < len(pools[k][src]) and pools[k][src][j] == s
            ids.append((src, j) if ok else None)
        M = np.asarray(r["M"])
        for i, a in enumerate(ids):
            if a is None or a[0] not in runs:
                continue
            for j, b in enumerate(ids):
                if b is not None and b[0] in runs and not np.isnan(M[i, j]):
                    known[k][(a, b)] = M[i, j]

out, todo_n = {}, 0
if not dry:
    from judge import lingo
for n, k in enumerate(keys):
    ids = [(r, j) for r in runs for j in range(len(pools[k][r]))]
    ss = [pools[k][r][j] for r, j in ids]
    m = len(ids)
    M = np.full((m, m), np.nan)
    for i, a in enumerate(ids):
        for j, b in enumerate(ids):
            v = known[k].get((a, b))
            if v is not None:
                M[i, j] = v
    todo = np.argwhere(np.isnan(M))
    todo_n += len(todo)
    if len(todo) and not dry:
        M[todo[:, 0], todo[:, 1]] = lingo([ss[i] for i in todo[:, 0]], [ss[j] for j in todo[:, 1]])
    out[k] = {"samples": ss, "src": [r for r, _ in ids], "M": M, "g": np.full(m, np.nan)}
    if n % 50 == 0:
        print(f"{n}/{len(keys)}", flush=True)
print(f"{len(keys)} events, {todo_n} pairs {'to score' if dry else 'scored'} "
      f"({todo_n / max(1, sum(len(o['samples']) ** 2 for o in out.values())):.0%} of all pairs)")
if not dry:
    name = "+".join(runs)
    if len(name) > 230:  # macOS caps file names at 255 bytes (5 runs x 3 looks hits it); short name + hash instead
        import hashlib
        name = f"{runs[0]}+{len(runs) - 1}more_{hashlib.md5(name.encode()).hexdigest()[:8]}"
    path = ROOT / f"data/runs/{runs[0]}/{split}_lingo_{name}.pkl"
    pickle.dump(out, open(path, "wb"))
    print(f"saved {path.name}")

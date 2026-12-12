"""Offline format check for a submission file (copied from the submit helper lb2.py, which is not part of this
repo). Counts only: never prints keys or rollout text."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ROLLOUTS = {1: 6, 2: 1}  # track -> rollouts per key


def expected_keys(track):
    import pandas as pd
    if track == 1:
        df = pd.read_parquet(ROOT / "data/ood_reasoning_test.parquet")
    else:
        df = pd.read_parquet(ROOT / "data/ood_reasoning.parquet").query('split == "val"')
    if "clip_id" in df.columns:
        df = df.set_index("clip_id")
    return {f"{cid}_{i}" for cid, ev in df["events"].items() if isinstance(ev, str)
            for i, _ in enumerate(json.loads(ev))}


def check_file(path, track):
    sub = json.load(open(path))
    keys, n = expected_keys(track), ROLLOUTS[track]
    if not isinstance(sub, dict):
        sys.exit("file is not a JSON object")
    missing, extra = len(keys - set(sub)), len(set(sub) - keys)
    bad = sum(not (isinstance(v, list) and len(v) == n and all(isinstance(x, str) and x.strip() for x in v))
              for v in sub.values())
    if missing or extra or bad:
        sys.exit(f"Track {track} check failed: {missing} missing keys, {extra} extra keys, "
                 f"{bad} keys without {n} non-empty rollout(s)")
    print(f"Track {track} file check OK: {len(sub)} keys, {n} rollout(s) each")

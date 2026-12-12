"""Offline drop-in for alpamayo1_5.load_physical_aiavdataset.load_physical_aiavdataset.

Reads the cache built by cache_events.py (data/cache/<split>/<clip_id>/) instead of streaming
from Hugging Face. Same output dict: keys, shapes, dtypes, camera order, ego-frame conventions.

    from cached_loader import load_cached
    data = load_cached(clip_id, t0_us, split="test")      # split optional: searched if omitted

Differences from the reference loader, all deliberate:
  * image_frames are H x W = 540 x 960 (cached size), not 1080 x 1920.
  * Frames are cached on a 10 Hz grid: t0 = event_start_timestamp + k * 100 ms, k = -15..+10 (the
    four input frames then sit at t0-0.3 s .. t0). On-grid t0 gives exactly the frames and
    timestamps the reference loader picks (same video reader, same frame lookup). For other t0 the
    loader works out which frame the reference would pick and uses it if it happens to be cached
    (roughly 1 in 3); otherwise strict=True raises and strict=False (default) uses the latest
    cached frame at or before that timestamp and warns.
  * Early t0 (the reference loader asserts t0 > 1.6 s; 10% of events start before that) is
    supported down to ~0.3 s with pad=True (default):
      - ego history before the first egomotion sample (-0.19 s) repeats the earliest pose;
      - a frame request before a camera's first frame is clamped to that first frame.
    The returned dict then has "padded": True and "padding": {"ego_history_steps": n,
    "frames_clamped": m}. "padded" is False (and "padding" absent) when nothing was padded; in
    that case outputs equal the reference loader's. pad=False restores the reference behaviour
    (assertion, error outside the clip). allow_short_history is a deprecated no-op.
  * Egomotion is the clip's full raw parquet, rebuilt through the same physical_ai_av classes, so
    ego tensors match the reference loader for any t0 that needs no padding.
"""

from __future__ import annotations

import functools
import io
import json
import tarfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.spatial.transform as spt
import torch
from einops import rearrange
from PIL import Image
from physical_ai_av import egomotion as _egomotion

DEFAULT_CACHE = Path(__file__).resolve().parents[1] / "data" / "cache"
SPLITS = ("test", "val", "train")
MIN_T0_US = 300_000  # lowest t0 the cache is built to serve (frames from t0-0.3 s >= clip start)

CAMERA_NAME_TO_INDEX = {
    "camera_cross_left_120fov": 0,
    "camera_front_wide_120fov": 1,
    "camera_cross_right_120fov": 2,
    "camera_rear_left_70fov": 3,
    "camera_rear_tele_30fov": 4,
    "camera_rear_right_70fov": 5,
    "camera_front_tele_30fov": 6,
}
DEFAULT_CAMERAS = [
    "camera_cross_left_120fov",
    "camera_front_wide_120fov",
    "camera_cross_right_120fov",
    "camera_front_tele_30fov",
]


class CacheMiss(KeyError):
    """The requested clip / camera / timestamp is not in the cache."""


def clip_dir(clip_id: str, split: str | None = None, cache_dir: str | Path | None = None) -> Path:
    root = Path(cache_dir) if cache_dir else DEFAULT_CACHE
    for sp in ([split] if split else SPLITS):
        d = root / sp / clip_id
        if (d / "pack.tar").exists() or (d / "meta.json").exists():
            return d
    raise CacheMiss(f"{clip_id} (split={split}) is not cached under {root}")


@functools.lru_cache(maxsize=4)
def _pack(path: str) -> dict | None:
    """Every cache file of a clip from <clip>/pack.tar, if there is one (modal_app.py::pack_all).
    On a Modal Volume each small file costs ~0.23 s to open, so the ~110 frame files made every
    training example take ~4 s; one tar per clip is a single read."""
    p = Path(path) / "pack.tar"
    if not p.exists():
        return None
    with tarfile.open(fileobj=io.BytesIO(p.read_bytes())) as tf:  # one big read, not ~230 small ones
        return {m.name: tf.extractfile(m).read() for m in tf.getmembers() if m.isfile()}


def _read(path: str, rel: str) -> bytes:
    pk = _pack(path)
    return pk[rel] if pk is not None else (Path(path) / rel).read_bytes()


@functools.lru_cache(maxsize=256)
def _meta(path: str) -> dict:
    return json.loads(_read(path, "meta.json"))


@functools.lru_cache(maxsize=128)
def _egomotion_interpolator(path: str):
    # Same construction as PhysicalAIAVDatasetInterface.get_clip_feature for "egomotion".
    df = pd.read_parquet(io.BytesIO(_read(path, "egomotion.parquet")))
    return _egomotion.EgomotionState.from_egomotion_df(df).create_interpolator(
        df["timestamp"].to_numpy(copy=True)
    )


@functools.lru_cache(maxsize=96)
def _read_jpeg(path: str, rel: str) -> np.ndarray:
    with Image.open(io.BytesIO(_read(path, rel))) as im:
        return np.asarray(im.convert("RGB"))


@functools.lru_cache(maxsize=512)
def _camera_tables(path: str, cam: str):
    """(requested->(frame_us, idx), sorted cached frame timestamps, file name by frame_us, frame_us by idx)."""
    c = _meta(path)["cameras"].get(cam)
    if c is None or c.get("status") != "ok":
        why = "not in cache meta" if c is None else f"status={c.get('status')}"
        raise CacheMiss(f"{cam} unavailable for this clip ({why})")
    exact, names, by_idx = {}, {}, {}
    for req, fts, fidx in c["pairs"]:
        exact[req] = (fts, fidx)
        names[fts] = f"f{fidx:04d}_{fts}.jpg"
        by_idx[fidx] = fts
    return exact, np.array(sorted(names), dtype=np.int64), names, by_idx


@functools.lru_cache(maxsize=256)
def _full_timestamps(path: str, cam: str) -> np.ndarray:
    with np.load(io.BytesIO(_read(path, "timestamps.npz"))) as z:
        return z[cam]


def _cached_frames(path: str, cam: str, wanted: np.ndarray, strict: bool, pad: bool):
    """(frames (N,H,W,3) uint8, frame timestamps (N,) int64, n clamped) for the wanted timestamps."""
    meta = _meta(path)["cameras"][cam]
    exact, cached_ts, names, by_idx = _camera_tables(path, cam)
    n_clamped = 0
    if pad:  # requests before the first frame take the first frame
        below = wanted < meta["ts_first"]
        n_clamped = int(below.sum())
        if n_clamped:
            wanted = np.where(below, meta["ts_first"], wanted).astype(np.int64)
    if not (wanted.min() >= meta["ts_first"] and wanted.max() <= meta["ts_last"]):
        raise ValueError(
            "Requested timestamps must be within the range of timestamps:\n"
            f"{wanted.min()=}, {wanted.max()=}\n"
            f"timestamps.min()={meta['ts_first']}, timestamps.max()={meta['ts_last']}"
        )
    out_ts, approx = [], []
    for w in wanted.tolist():
        if w in exact:
            out_ts.append(exact[w][0])
            continue
        # Off the grid: which frame would the reference loader pick (latest frame at or before w)?
        full = _full_timestamps(path, cam)
        fidx = int(np.searchsorted(full, w, side="right")) - 1
        if fidx in by_idx:
            out_ts.append(by_idx[fidx])
            continue
        if strict:
            raise CacheMiss(
                f"{cam}: the frame for timestamp {w} was not cached (t0 should be "
                "event_start_timestamp + k*100000 us, k in [-15, 10])"
            )
        j = int(np.searchsorted(cached_ts, w, side="right")) - 1
        if j < 0:
            raise CacheMiss(f"{cam}: no cached frame at or before {w}")
        out_ts.append(int(cached_ts[j]))
        approx.append(w - int(cached_ts[j]))
    if approx:
        warnings.warn(
            f"{cam}: {len(approx)} of {len(wanted)} requested frames are off the cached 10 Hz grid; "
            f"used the latest cached frame at or before each (up to {max(approx) / 1000:.0f} ms older). "
            "Use t0 = event_start_timestamp + k*100000 us for exact reference-loader frames.",
            stacklevel=3,
        )
    frames = np.stack([_read_jpeg(path, f"frames/{cam}/{names[t]}") for t in out_ts])
    return frames, np.array(out_ts, dtype=np.int64), n_clamped


def load_cached(
    clip_id: str,
    t0_us: int = 5_100_000,
    split: str | None = None,
    *,
    cache_dir: str | Path | None = None,
    num_history_steps: int = 16,
    num_future_steps: int = 64,
    time_step: float = 0.1,
    camera_features: list | None = None,
    num_frames: int = 4,
    strict: bool = False,
    pad: bool = True,
    allow_short_history: bool | None = None,  # deprecated no-op (padding is the default now)
    pad_future: bool = False,  # SFT: future poses past the clip end repeat the last one (unused there)
) -> dict:
    """Cached equivalent of load_physical_aiavdataset(clip_id, t0_us, ...). See module docstring."""
    path = str(clip_dir(clip_id, split, cache_dir))
    if camera_features is None:
        camera_features = list(DEFAULT_CAMERAS)

    egomotion = _egomotion_interpolator(path)
    ego_first, _ego_last = egomotion.time_range

    # ---- everything below mirrors load_physical_aiavdataset, except the marked padding steps ----
    history_offsets_us = np.arange(
        -(num_history_steps - 1) * time_step * 1_000_000,
        time_step * 1_000_000 / 2,
        time_step * 1_000_000,
    ).astype(np.int64)
    history_timestamps = t0_us + history_offsets_us

    future_offsets_us = np.arange(
        time_step * 1_000_000,
        (num_future_steps + 0.5) * time_step * 1_000_000,
        time_step * 1_000_000,
    ).astype(np.int64)
    future_timestamps = t0_us + future_offsets_us

    n_pad_ego = 0
    if pad:
        # PADDING: history steps before the first egomotion sample repeat the earliest pose.
        if t0_us < ego_first:
            raise ValueError(f"t0_us={t0_us} is before the clip's first egomotion sample ({ego_first})")
        n_pad_ego = int((history_timestamps < ego_first).sum())
        history_eval = np.maximum(history_timestamps, ego_first)
    else:
        assert t0_us > num_history_steps * time_step * 1_000_000, (
            "t0_us must be greater than the history time range"
        )
        history_eval = history_timestamps

    ego_history = egomotion(history_eval)
    ego_history_xyz = ego_history.pose.translation
    ego_history_quat = ego_history.pose.rotation.as_quat()

    ego_future = egomotion(np.minimum(future_timestamps, _ego_last) if pad_future else future_timestamps)
    ego_future_xyz = ego_future.pose.translation
    ego_future_quat = ego_future.pose.rotation.as_quat()

    t0_xyz = ego_history_xyz[-1].copy()
    t0_quat = ego_history_quat[-1].copy()
    t0_rot = spt.Rotation.from_quat(t0_quat)
    t0_rot_inv = t0_rot.inv()

    ego_history_xyz_local = t0_rot_inv.apply(ego_history_xyz - t0_xyz)
    ego_future_xyz_local = t0_rot_inv.apply(ego_future_xyz - t0_xyz)

    ego_history_rot_local = (t0_rot_inv * spt.Rotation.from_quat(ego_history_quat)).as_matrix()
    ego_future_rot_local = (t0_rot_inv * spt.Rotation.from_quat(ego_future_quat)).as_matrix()

    ego_history_xyz_tensor = (
        torch.from_numpy(ego_history_xyz_local).float().unsqueeze(0).unsqueeze(0)
    )
    ego_history_rot_tensor = (
        torch.from_numpy(ego_history_rot_local).float().unsqueeze(0).unsqueeze(0)
    )
    ego_future_xyz_tensor = torch.from_numpy(ego_future_xyz_local).float().unsqueeze(0).unsqueeze(0)
    ego_future_rot_tensor = torch.from_numpy(ego_future_rot_local).float().unsqueeze(0).unsqueeze(0)

    image_frames_list = []
    camera_indices_list = []
    timestamps_list = []
    n_clamped = 0

    image_timestamps = np.array(
        [t0_us - (num_frames - 1 - i) * int(time_step * 1_000_000) for i in range(num_frames)],
        dtype=np.int64,
    )

    for cam_feature in camera_features:
        frames, frame_timestamps, n_cl = _cached_frames(path, cam_feature, image_timestamps, strict, pad)
        n_clamped += n_cl

        frames_tensor = torch.from_numpy(frames)
        frames_tensor = rearrange(frames_tensor, "t h w c -> t c h w")

        if isinstance(cam_feature, str):
            cam_name = cam_feature.split("/")[-1] if "/" in cam_feature else cam_feature
            cam_name = cam_name.lower()
        else:
            raise ValueError(f"Unexpected camera feature type: {type(cam_feature)}")
        cam_idx = CAMERA_NAME_TO_INDEX.get(cam_name, 0)

        image_frames_list.append(frames_tensor)
        camera_indices_list.append(cam_idx)
        timestamps_list.append(torch.from_numpy(frame_timestamps.astype(np.int64)))

    image_frames = torch.stack(image_frames_list, dim=0)
    camera_indices = torch.tensor(camera_indices_list, dtype=torch.int64)
    all_timestamps = torch.stack(timestamps_list, dim=0)

    sort_order = torch.argsort(camera_indices)
    image_frames = image_frames[sort_order]
    camera_indices = camera_indices[sort_order]
    all_timestamps = all_timestamps[sort_order]

    camera_tmin = all_timestamps.min()
    relative_timestamps = (all_timestamps - camera_tmin).float() * 1e-6

    out = {
        "image_frames": image_frames,
        "camera_indices": camera_indices,
        "ego_history_xyz": ego_history_xyz_tensor,
        "ego_history_rot": ego_history_rot_tensor,
        "ego_future_xyz": ego_future_xyz_tensor,
        "ego_future_rot": ego_future_rot_tensor,
        "relative_timestamps": relative_timestamps,
        "absolute_timestamps": all_timestamps,
        "t0_us": t0_us,
        "clip_id": clip_id,
        "padded": bool(n_pad_ego or n_clamped),
    }
    if out["padded"]:
        out["padding"] = {"ego_history_steps": n_pad_ego, "frames_clamped": n_clamped}
    return out


# ---- helpers for choosing t0 ------------------------------------------------------------------


def cached_events(clip_id: str, split: str | None = None, cache_dir=None) -> list[dict]:
    """The clip's cached events: event_start_frame / event_start_timestamp (+ wide-camera frame)."""
    return _meta(str(clip_dir(clip_id, split, cache_dir)))["events"]


def t0_grid(event_start_timestamp: int, lo_s: float = -1.5, hi_s: float = 1.0, step_s: float = 0.1,
            min_t0_us: int = MIN_T0_US) -> list[int]:
    """t0 values (us) on the cache grid for one event, within [event+lo_s, event+hi_s] and >= min_t0_us.
    (valid_t0s also checks the cache itself.)"""
    n_lo, n_hi = round(lo_s / step_s), round(hi_s / step_s)
    t0s = [event_start_timestamp + k * round(step_s * 1e6) for k in range(n_lo, n_hi + 1)]
    return [t for t in t0s if t >= min_t0_us]


def _first_frame_cached(meta_cam: dict) -> bool:
    return any(p[2] == 0 for p in meta_cam["pairs"])


def valid_t0s(clip_id: str, event_start_timestamp: int, split: str | None = None, cache_dir=None,
              num_frames: int = 4, time_step: float = 0.1, min_t0_us: int = MIN_T0_US) -> list[int]:
    """t0 values (us) the cache serves exactly for this event: on the 100 ms grid within
    [event-1.5 s, event+1.0 s], t0 >= min_t0_us (default 0.3 s), every needed frame cached for every
    available camera (a request before a camera's first frame counts as cached when that first
    frame is). Early t0 values come back with "padded": True from load_cached."""
    meta = _meta(str(clip_dir(clip_id, split, cache_dir)))
    cams = [c for c in DEFAULT_CAMERAS if meta["cameras"].get(c, {}).get("status") == "ok"]
    have = {c: {r for r, _, _ in meta["cameras"][c]["pairs"]} for c in cams}
    first = {c: meta["cameras"][c]["ts_first"] for c in cams}
    has_first = {c: _first_frame_cached(meta["cameras"][c]) for c in cams}
    step = int(time_step * 1_000_000)
    out = []
    for k in range(-15, 11):
        t0 = event_start_timestamp + k * step
        if t0 < min_t0_us or t0 < meta["egomotion"]["ts_first"]:
            continue
        need = [t0 - (num_frames - 1 - i) * step for i in range(num_frames)]
        if all(n in have[c] or (n < first[c] and has_first[c]) for c in cams for n in need):
            out.append(t0)
    return out


def needs_padding(clip_id: str, t0_us: int, split: str | None = None, cache_dir=None,
                  num_history_steps: int = 16, num_frames: int = 4, time_step: float = 0.1) -> bool:
    """Whether load_cached(clip_id, t0_us) will pad (same rule as load_cached, without loading)."""
    meta = _meta(str(clip_dir(clip_id, split, cache_dir)))
    step = int(time_step * 1_000_000)
    if t0_us - (num_history_steps - 1) * step < meta["egomotion"]["ts_first"]:
        return True
    oldest_frame = t0_us - (num_frames - 1) * step
    return any(
        c.get("status") == "ok" and oldest_frame < c["ts_first"] for c in meta["cameras"].values()
    )


def iter_cached(split: str, cache_dir=None):
    """Yield (clip_id, events) for every complete cached clip in a split."""
    root = (Path(cache_dir) if cache_dir else DEFAULT_CACHE) / split
    for d in sorted(root.glob("*/meta.json")):
        m = json.loads(d.read_text())
        yield m["clip_id"], m["events"]

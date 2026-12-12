#!/usr/bin/env python
"""Cache camera frames + egomotion around labeled events, so Alpamayo 1.5 can run offline.

For every event (test split first, then val) it stores, per clip:

    data/cache/<split>/<clip_id>/
        meta.json            index + provenance; written last, so its presence means "done"
        egomotion.parquet    the clip's raw egomotion parquet, byte for byte (tiny)
        timestamps.npz       full per-camera frame-timestamp arrays (int64, microseconds)
        frames/<camera>/f<idx>_<frame_us>.jpg    JPEG q92, 960x540, actual frame timestamp in the name

Early events (before 2 s) also cache each camera's first video frame, which cached_loader clamps
to when a request falls before the clip's first frame. (--fix-first-frames adds it to clips cached
before that rule existed.)

Frame grid: for each event, one frame per camera every 0.1 s at
event_start + k*0.1 s, k = -18..+10. That covers t0 in [event-1.5 s, event+1.0 s] including the
three earlier frames each 4-frame input needs (t0-0.3 .. t0). Each grid point stores the frame the
reference loader would pick for that timestamp (latest frame at or before it, same code path).

How it reads the dataset: physical_ai_av streams chunk zips from the Hub with HTTP range reads. The
stock loader pulls each camera's whole 20 s mp4 (10-25 MB). The mp4s are stored (not compressed) in
the zip, HEVC, moov atom at the end, one keyframe per second. So this script reads only the moov
atom plus the byte range holding the GOPs it needs (about 2 MB per camera), puts them into a
zero-padded copy of the mp4, and decodes with the same SeekVideoReader the reference loader uses.
If anything about that looks unexpected it falls back to downloading the whole mp4 (same frames).

Usage (from rt/):
    uv run python cache_events.py                 # test then val, resumable
    uv run python cache_events.py --status        # progress
    uv run python cache_events.py --only <clip_id> [<clip_id> ...] --splits test val
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import logging
import os
import shutil
import signal
import struct
import sys
import threading
import time
import traceback
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import av
import numpy as np
import pandas as pd
from huggingface_hub import constants as _hfc
from huggingface_hub import hf_file_system as _hffs
from huggingface_hub import hf_hub_url
from huggingface_hub.utils import hf_raise_for_status, http_backoff
from PIL import Image

import physical_ai_av
from physical_ai_av.video import SeekVideoReader

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = DATA / "cache"
META_CACHE = CACHE / "_hf_meta"  # physical_ai_av metadata (features.csv, clip_index, presence)

FORMAT_VERSION = 1

# (feature name, model camera index). Same cameras / indices as the reference loader.
CAMERAS = {
    "camera_cross_left_120fov": 0,
    "camera_front_wide_120fov": 1,
    "camera_cross_right_120fov": 2,
    "camera_front_tele_30fov": 6,
}
STEP_US = 100_000
GRID_START_US = -1_800_000  # t0 window starts at -1.5 s; its 4-frame stack reaches 0.3 s further back
GRID_END_US = 1_000_000
T0_WINDOW_US = (-1_500_000, 1_000_000)
EARLY_US = 2_000_000  # events before this also cache each camera's first frame (loader clamps to it)

TAIL_BYTES = 128 * 1024  # one request that holds the zip end records + central directory (~35 KB)
READ_BLOCK = 64 * 1024
MERGE_GAP = 256 * 1024  # merge byte ranges closer than this into one request
MARGINS = (6, 24)  # extra packets after the last wanted one (decoder reorder flush); then full mp4
MIN_FREE_GB = 6.0  # pause while the disk has less free space than this

log = logging.getLogger("cache")
STOP = threading.Event()


@dataclass
class Cfg:
    width: int = 960
    height: int = 540
    quality: int = 92
    workers: int = 6
    max_gb: float = 10.0
    min_free_gb: float = MIN_FREE_GB
    sparse: bool = True
    retries: int = 3


CFG = Cfg()

# ----------------------------------------------------------------------------------------------
# network accounting (counts every ranged GET, per thread and in total)
# ----------------------------------------------------------------------------------------------


class _ThreadNet(threading.local):
    bytes = 0
    reqs = 0


_tnet = _ThreadNet()
_gnet = {"bytes": 0, "reqs": 0}
_glock = threading.Lock()
RETRY_STATUS = (429, 500, 502, 503, 504)


def _fetch_range_cdn(self, start, end):
    """HfFileSystemFile._fetch_range with two changes: it remembers the CDN URL the first request
    was redirected to (later ranges of the same file skip the huggingface.co hop, which is the
    rate-limited one), and it retries 429 as well as 5xx. Counts bytes and requests."""
    rng = {"range": f"bytes={start}-{end - 1}"}
    r = None
    cdn = getattr(self, "_cdn_url", None)
    if cdn:
        r = http_backoff("GET", cdn, headers=rng, timeout=_hfc.HF_HUB_DOWNLOAD_TIMEOUT,
                         retry_on_status_codes=RETRY_STATUS)
        if r.status_code in (400, 401, 403, 404):  # signed URL expired or refused: go back to the Hub
            self._cdn_url = None
            r = None
    if r is None:
        rp = self.resolved_path
        url = hf_hub_url(repo_id=rp.repo_id, revision=rp.revision, filename=rp.path_in_repo,
                         repo_type=rp.repo_type, endpoint=self.fs.endpoint)
        r = http_backoff("GET", url, headers={**rng, **self.fs._api._build_hf_headers()},
                         timeout=_hfc.HF_HUB_DOWNLOAD_TIMEOUT, retry_on_status_codes=RETRY_STATUS)
        hf_raise_for_status(r)
        if r.history:
            self._cdn_url = r.url
    else:
        hf_raise_for_status(r)
    out = r.content
    _tnet.bytes += len(out)
    _tnet.reqs += 1
    with _glock:
        _gnet["bytes"] += len(out)
        _gnet["reqs"] += 1
    return out


_hffs.HfFileSystemFile._fetch_range = _fetch_range_cdn


# ----------------------------------------------------------------------------------------------
# remote zip access
# ----------------------------------------------------------------------------------------------


class SparseUnavailable(Exception):
    """The partial-read path does not apply to this member; use the whole-member path."""


class RemoteZip:
    """A chunk zip on the Hub. Opens with one request (tail), then reads only the ranges asked for."""

    def __init__(self, fs, url: str, size: int | None):
        kw = {"size": size} if size else {}
        self.f = fs.open(url, "rb", block_size=READ_BLOCK, **kw)
        n = self.f.size
        tail = min(n, TAIL_BYTES)
        self.f.seek(n - tail)
        self.f.read(tail)  # primes the read-ahead cache with the end records + central directory
        self.zf = zipfile.ZipFile(self.f)

    def close(self):
        try:
            self.zf.close()
        finally:
            self.f.close()

    def getinfo(self, name: str):
        try:
            return self.zf.getinfo(name)
        except KeyError:
            return None

    def read(self, zi) -> bytes:
        return self.zf.read(zi)

    def fetch(self, start: int, end: int) -> bytes:
        end = min(end, self.f.size)
        if end <= start:
            return b""
        return self.f._fetch_range(start, end)

    def read_member(self, zi) -> bytes:
        """Whole member in one request (small members); falls back to zipfile's own reader."""
        try:
            start = zi.header_offset
            blob = self.fetch(start, start + 30 + len(zi.filename.encode()) + 300 + zi.compress_size)
            return member_from_blob(zi, blob, start)
        except SparseUnavailable:
            return self.read(zi)


def member_from_blob(zi, blob: bytes, blob_start: int) -> bytes:
    """Extract a zip member from `blob`, a byte string that starts at absolute offset `blob_start`."""
    o = zi.header_offset - blob_start
    if o < 0 or blob[o : o + 4] != b"PK\x03\x04":
        raise SparseUnavailable("bad local header")
    nl, el = struct.unpack("<HH", blob[o + 26 : o + 30])
    start = o + 30 + nl + el
    raw = blob[start : start + zi.compress_size]
    if len(raw) != zi.compress_size:
        raise SparseUnavailable("short member")
    if zi.compress_type == zipfile.ZIP_STORED:
        data = raw
    elif zi.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(raw, -15)
    else:
        raise SparseUnavailable("unsupported compression")
    if len(data) != zi.file_size or (zlib.crc32(data) & 0xFFFFFFFF) != zi.CRC:
        raise SparseUnavailable("member size/crc mismatch")
    return data


def _mp4_locate_moov(lead: bytes, member_size: int):
    """Return the offset of the moov atom inside the mp4, or None. Walks top-level atoms in `lead`."""
    pos = 0
    while pos + 8 <= len(lead):
        size, typ = struct.unpack(">I4s", lead[pos : pos + 8])
        if size == 1:
            if pos + 16 > len(lead):
                break
            size = struct.unpack(">Q", lead[pos + 8 : pos + 16])[0]
        elif size == 0:
            size = member_size - pos
        if typ == b"moov":
            return pos
        if size < 8:
            return None
        pos += size
    # Walked past the bytes we have (typical: ftyp, free, mdat, then moov). The atom at `pos` is
    # the next one; the caller checks that it really is moov after fetching it.
    return pos if 0 < pos < member_size else None


def _packet_table(buf: bytes):
    """(pos, size, pts, is_key) for every video packet in decode order, demuxed from `buf`."""
    c = av.open(io.BytesIO(buf))
    try:
        s = c.streams.video[0]
        return [
            (p.pos, p.size, p.pts, bool(p.is_keyframe))
            for p in c.demux(s)
            if p.size > 0 and p.pts is not None
        ]
    finally:
        c.close()


def _plan_ranges(moov_only: bytes, ts: np.ndarray, grids: list[np.ndarray], margin: int):
    """Byte ranges (inside the mp4) the reference decoder will read for these grids."""
    rd = SeekVideoReader(video_data=io.BytesIO(moov_only), timestamps=ts)
    try:
        ppf, start_pts, key_pts = rd.pts_per_frame, rd.start_time_pts, rd._key_pts
        rows = _packet_table(moov_only)
        if len(rows) < 2 or any(r[0] is None or r[0] < 0 for r in rows):
            raise SparseUnavailable("no packet offsets")
        pos = np.array([r[0] for r in rows], dtype=np.int64)
        size = np.array([r[1] for r in rows], dtype=np.int64)
        pts = np.array([r[2] for r in rows], dtype=np.int64)
        is_key = np.array([r[3] for r in rows])
        fnum = np.rint(pts / ppf).astype(np.int64)  # the reference decoder's frame numbering
        n = len(rows)
        spans = []  # (first_packet, last_packet) in decode order
        if start_pts is not None and key_pts[0] > start_pts:
            # reference code decodes the first frame once to "avoid potential corruption"
            spans.append((0, min(n - 1, 2 + margin)))
        for grid in grids:
            g = grid[(grid >= ts.min()) & (grid <= ts.max())]
            if len(g) == 0:
                continue
            frames = np.unique(np.searchsorted(ts, g, side="right") - 1)
            tpts = start_pts + ppf * frames
            pre, post = frames[tpts < key_pts[0]], frames[tpts >= key_pts[0]]
            if len(pre):
                last = int(np.flatnonzero(np.isin(fnum, pre)).max())
                spans.append((0, min(n - 1, last + margin)))
            if len(post):
                prev = rd._prev_key_pts(start_pts + ppf * post)
                for kp in np.unique(prev):
                    wanted = post[prev == kp]
                    first = np.flatnonzero((pts == kp) & is_key)
                    if len(first) == 0:
                        raise SparseUnavailable("keyframe packet not found")
                    last = int(np.flatnonzero(np.isin(fnum, wanted)).max())
                    spans.append((int(first[0]), min(n - 1, last + margin)))
        ranges = []
        for a, b in spans:
            lo = int(pos[a : b + 1].min())
            hi = int((pos[a : b + 1] + size[a : b + 1]).max())
            ranges.append((lo, hi))
        ranges.sort()
        merged = []
        for lo, hi in ranges:
            if merged and lo - merged[-1][1] <= MERGE_GAP:
                merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
            else:
                merged.append((lo, hi))
        return merged
    finally:
        rd.close()


def read_video_sparse(rz: RemoteZip, zv, zt, grids: list[np.ndarray], margin: int, want_first: bool = False):
    """Fetch a zero-padded copy of the mp4 holding only what decoding `grids` needs.

    Requests: local header + leading atoms, moov (+ the timestamps member right behind it), then
    the planned byte range(s). Returns (mp4 bytes, frame timestamps array, bytes fetched).
    Raises SparseUnavailable for unexpected layouts.
    """
    if zv.compress_type != zipfile.ZIP_STORED:
        raise SparseUnavailable("mp4 member is compressed")
    msize = zv.file_size
    head = rz.fetch(zv.header_offset, zv.header_offset + 30 + len(zv.filename.encode()) + 600)
    if head[:4] != b"PK\x03\x04":
        raise SparseUnavailable("bad local header")
    nl, el = struct.unpack("<HH", head[26:30])
    data_off = zv.header_offset + 30 + nl + el
    lead = head[30 + nl + el :]
    moov_at = _mp4_locate_moov(lead, msize)
    if moov_at is None:
        raise SparseUnavailable("moov not found")
    vid_end = data_off + msize
    ts_end = None
    if 0 <= zt.header_offset - vid_end <= 64:  # timestamps member sits right behind the mp4
        ts_end = zt.header_offset + 30 + len(zt.filename.encode()) + 300 + zt.compress_size
    blob = rz.fetch(data_off + moov_at, ts_end or vid_end)
    moov = blob[: vid_end - (data_off + moov_at)]
    if len(moov) < 16 or moov[4:8] != b"moov":
        raise SparseUnavailable("atom after mdat is not moov")
    ts_bytes = None
    if ts_end:
        try:
            ts_bytes = member_from_blob(zt, blob, data_off + moov_at)
        except SparseUnavailable:
            ts_bytes = None
    if ts_bytes is None:
        ts_bytes = rz.read_member(zt)
    ts = pd.read_parquet(io.BytesIO(ts_bytes))["timestamp"].to_numpy(copy=True)
    if want_first:
        grids = [*grids, np.array([ts[0]], dtype=np.int64)]
    buf = bytearray(msize)
    buf[: len(lead)] = lead[:msize]
    buf[moov_at:msize] = moov[: msize - moov_at]
    fetched = len(head) + len(blob)
    for lo, hi in _plan_ranges(bytes(buf), ts, grids, margin):
        chunk = rz.fetch(data_off + lo, data_off + hi)
        if len(chunk) != hi - lo:
            raise SparseUnavailable("short range read")
        buf[lo:hi] = chunk
        fetched += len(chunk)
    return bytes(buf), ts, fetched


def decode_grids(mp4: bytes, ts: np.ndarray, grids: list[np.ndarray]):
    """Decode with the reference reader. Yields (grid, frames (N,H,W,3), frame_ts, frame_idx)."""
    rd = SeekVideoReader(video_data=io.BytesIO(mp4), timestamps=ts)
    try:
        for grid in grids:
            g = grid[(grid >= ts.min()) & (grid <= ts.max())]
            if len(g) == 0:
                continue
            frames, fts = rd.decode_images_from_timestamps(g)
            fidx = np.searchsorted(ts, g, side="right") - 1
            if not np.array_equal(ts[fidx], fts):
                raise RuntimeError("frame timestamps disagree with index lookup")
            yield g, frames, fts, fidx
    finally:
        rd.close()


# ----------------------------------------------------------------------------------------------
# one clip
# ----------------------------------------------------------------------------------------------


def jpeg_save(arr: np.ndarray, path: Path) -> int:
    im = Image.fromarray(arr)
    if im.size != (CFG.width, CFG.height):
        im = im.resize((CFG.width, CFG.height), Image.Resampling.LANCZOS)
    im.save(path, "JPEG", quality=CFG.quality)
    return path.stat().st_size


@dataclass
class Ctx:
    avdi: physical_ai_av.PhysicalAIAVDatasetInterface
    sizes: dict = field(default_factory=dict)  # repo path -> zip size in bytes


def open_zip(ctx: Ctx, repo_path: str) -> RemoteZip:
    a = ctx.avdi
    url = f"datasets/{a.repo_id}@{a.revision}/{repo_path}"
    return RemoteZip(a.fs, url, ctx.sizes.get(repo_path))


def decode_and_save(mp4: bytes, ts_raw: np.ndarray, grids, cam_dir: Path, timers, want_first: bool = False):
    """Decode the grid frames with the reference reader and write the JPEGs. Idempotent."""
    shutil.rmtree(cam_dir, ignore_errors=True)
    cam_dir.mkdir(parents=True, exist_ok=True)
    if want_first:  # also the camera's first frame, for clamping at the clip start
        grids = [*grids, np.array([ts_raw[0]], dtype=np.int64)]
    pairs, saved, nbytes, src_hw = [], {}, 0, None
    td = time.time()
    for g, frames, fts, fidx in decode_grids(mp4, ts_raw, grids):
        timers["dec"] += time.time() - td
        te = time.time()
        src_hw = [int(frames.shape[1]), int(frames.shape[2])]
        for gi, fr, ft, fi in zip(g, frames, fts, fidx):
            if int(ft) not in saved:
                name = f"f{int(fi):04d}_{int(ft)}.jpg"
                nbytes += jpeg_save(fr, cam_dir / name)
                saved[int(ft)] = name
            pairs.append([int(gi), int(ft), int(fi)])
        timers["enc"] += time.time() - te
        td = time.time()
    return pairs, saved, nbytes, src_hw


def process_camera(ctx, clip_id, cam, events, out_dir: Path, timers, want_first: bool = False):
    """Returns the camera's meta dict. Raises on transient failure."""
    a = ctx.avdi
    chunk = int(a.get_clip_chunk(clip_id))
    names = a.features.get_clip_files_in_zip(clip_id, cam)
    repo_path = a.features.get_chunk_feature_filename(chunk, cam)
    cam_dir = out_dir / "frames" / cam
    tn = time.time()
    rz = open_zip(ctx, repo_path)
    try:
        zv, zt = rz.getinfo(names["video"]), rz.getinfo(names["frame_timestamps"])
        if zv is None or zt is None:
            return {"index": CAMERAS[cam], "status": "missing", "error": "member not in zip"}
        timers["net"] += time.time() - tn
        grids = [
            ev["event_start_timestamp"] + np.arange(GRID_START_US, GRID_END_US + 1, STEP_US, dtype=np.int64)
            for ev in events
        ]
        result, mode, vbytes, ts_raw = None, "full", 0, None
        if CFG.sparse:
            for margin in MARGINS:
                try:
                    tn = time.time()
                    mp4, ts_raw, vbytes = read_video_sparse(rz, zv, zt, grids, margin, want_first)
                    timers["net"] += time.time() - tn
                    result = decode_and_save(mp4, ts_raw, grids, cam_dir, timers, want_first)
                    mode = f"sparse(m{margin})"
                    break
                except Exception as e:  # noqa: BLE001 - any failure: retry wider, then whole mp4
                    log.debug("sparse m%d failed for %s %s: %r", margin, clip_id, cam, e)
        if result is None:
            tn = time.time()
            ts_raw = pd.read_parquet(io.BytesIO(rz.read_member(zt)))["timestamp"].to_numpy(copy=True)
            mp4 = rz.read(zv)
            vbytes = len(mp4)
            timers["net"] += time.time() - tn
            result = decode_and_save(mp4, ts_raw, grids, cam_dir, timers, want_first)
            mode = "full"
    finally:
        rz.close()
    pairs, saved, nbytes, src_hw = result
    return {
        "index": CAMERAS[cam],
        "status": "ok",
        "mode": mode,
        "src_hw": src_hw,
        "n_video_frames": int(len(ts_raw)),
        "ts_first": int(ts_raw[0]),
        "ts_last": int(ts_raw[-1]),
        "video_bytes_fetched": int(vbytes),
        "n_jpeg": len(saved),
        "jpeg_bytes": int(nbytes),
        "pairs": pairs,  # [requested_us, frame_us, frame_idx]
        "_ts": ts_raw,
    }


def process_clip(ctx: Ctx, split: str, clip_id: str, events: list[dict], cluster: str):
    """Build data/cache/<split>/<clip_id>. Returns a stats dict. Raises on failure."""
    a = ctx.avdi
    final = CACHE / split / clip_id
    tmp = CACHE / split / f"{clip_id}.tmp{os.getpid()}_{threading.get_ident()}"
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "frames").mkdir(parents=True)
    _tnet.bytes = _tnet.reqs = 0
    timers = {"net": 0.0, "dec": 0.0, "enc": 0.0}
    t_all = time.time()
    want_first = any(ev["event_start_timestamp"] < EARLY_US for ev in events)
    try:
        chunk = int(a.get_clip_chunk(clip_id))
        # egomotion: the raw parquet, stored byte for byte
        t = time.time()
        ego_name = a.features.get_clip_files_in_zip(clip_id, "egomotion")["egomotion"]
        rz = open_zip(ctx, a.features.get_chunk_feature_filename(chunk, "egomotion"))
        try:
            zi = rz.getinfo(ego_name)
            if zi is None:
                raise FileNotFoundError(f"{ego_name} not in egomotion zip")
            ego_bytes = rz.read_member(zi)
        finally:
            rz.close()
        timers["net"] += time.time() - t
        (tmp / "egomotion.parquet").write_bytes(ego_bytes)
        ego_ts = pd.read_parquet(io.BytesIO(ego_bytes), columns=["timestamp"])["timestamp"].to_numpy()

        cams, ts_store = {}, {}
        for cam in CAMERAS:
            if not bool(a.feature_presence.at[clip_id, cam]):
                cams[cam] = {"index": CAMERAS[cam], "status": "absent", "error": "feature_presence says no"}
                continue
            last_err = None
            for attempt in range(CFG.retries):
                try:
                    shutil.rmtree(tmp / "frames" / cam, ignore_errors=True)
                    cams[cam] = process_camera(ctx, clip_id, cam, events, tmp, timers, want_first)
                    break
                except Exception as e:  # noqa: BLE001
                    last_err = e
                    log.warning("%s %s %s attempt %d/%d: %r", split, clip_id, cam, attempt + 1, CFG.retries, e)
                    time.sleep(2.0 * (attempt + 1))
            else:
                raise RuntimeError(f"{cam}: {last_err!r}") from last_err
            if "_ts" in cams[cam]:
                ts_store[cam] = cams[cam].pop("_ts")

        n_ok = sum(c["status"] == "ok" for c in cams.values())
        if n_ok == 0:
            raise RuntimeError("no camera produced frames")
        wide = ts_store.get("camera_front_wide_120fov")
        ev_meta = []
        for ev in events:
            m = dict(ev)
            if wide is not None:
                j = int(np.searchsorted(wide, ev["event_start_timestamp"], side="right")) - 1
                m["wide_frame_us"] = int(wide[j]) if j >= 0 else None
                m["event_minus_wide_frame_us"] = int(ev["event_start_timestamp"] - wide[j]) if j >= 0 else None
            ev_meta.append(m)
        np.savez_compressed(tmp / "timestamps.npz", **ts_store)
        jpeg_bytes = sum(c.get("jpeg_bytes", 0) for c in cams.values())
        n_jpeg = sum(c.get("n_jpeg", 0) for c in cams.values())
        meta = {
            "format": FORMAT_VERSION,
            "clip_id": clip_id,
            "split": split,
            "chunk": chunk,
            "revision": a.revision,
            "event_cluster": cluster,
            "created": dt.datetime.now().isoformat(timespec="seconds"),
            "out_size_wh": [CFG.width, CFG.height],
            "jpeg_quality": CFG.quality,
            "resample": "PIL LANCZOS",
            "grid": {"step_us": STEP_US, "start_us": GRID_START_US, "end_us": GRID_END_US,
                     "t0_window_us": list(T0_WINDOW_US)},
            "events": ev_meta,
            "egomotion": {"file": "egomotion.parquet", "n": int(len(ego_ts)),
                          "ts_first": int(ego_ts.min()), "ts_last": int(ego_ts.max())},
            "cameras": cams,
            "first_frame_cached": want_first,
            "complete": True,  # transient failures raise instead; "absent"/"missing" cameras are final
            "n_cameras_ok": n_ok,
            "stats": {"seconds": round(time.time() - t_all, 2), "net_bytes": int(_tnet.bytes),
                      "net_requests": int(_tnet.reqs), "jpeg_bytes": int(jpeg_bytes), "n_jpeg": int(n_jpeg),
                      **{f"t_{k}": round(v, 2) for k, v in timers.items()}},
        }
        (tmp / "meta.json").write_text(json.dumps(meta, separators=(",", ":")))
        shutil.rmtree(final, ignore_errors=True)
        os.replace(tmp, final)
        return {"jpeg_bytes": jpeg_bytes, "n_jpeg": n_jpeg, "net_bytes": int(_tnet.bytes), "n_ok": n_ok,
                "seconds": time.time() - t_all, **timers,
                "modes": sorted({c.get("mode", "-") for c in cams.values()})}
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def add_first_frame(ctx: Ctx, split: str, clip_id: str) -> dict:
    """Add every camera's first video frame (idx 0) to an already cached clip, in place.

    The loader clamps frame requests that precede the first frame to it, so clips with early
    events need it cached. Reads about 150 KB per camera. meta.json is rewritten last.
    """
    a = ctx.avdi
    d = CACHE / split / clip_id
    meta = json.loads((d / "meta.json").read_text())
    chunk = int(a.get_clip_chunk(clip_id))
    _tnet.bytes = _tnet.reqs = 0
    added, jpeg_bytes = 0, 0
    for cam, c in meta["cameras"].items():
        if c.get("status") != "ok" or any(p[2] == 0 for p in c["pairs"]):
            continue
        names = a.features.get_clip_files_in_zip(clip_id, cam)
        last_err = None
        for attempt in range(CFG.retries):
            rz = open_zip(ctx, a.features.get_chunk_feature_filename(chunk, cam))
            try:
                zv, zt = rz.getinfo(names["video"]), rz.getinfo(names["frame_timestamps"])
                try:
                    mp4, ts, _ = read_video_sparse(rz, zv, zt, [], MARGINS[0], True)
                    out = list(decode_grids(mp4, ts, [np.array([ts[0]], dtype=np.int64)]))[0]
                except Exception:  # noqa: BLE001 - whole mp4 instead
                    ts = pd.read_parquet(io.BytesIO(rz.read_member(zt)))["timestamp"].to_numpy(copy=True)
                    out = list(decode_grids(rz.read(zv), ts, [np.array([ts[0]], dtype=np.int64)]))[0]
                _g, frames, fts, fidx = out
                if int(fidx[0]) != 0 or int(fts[0]) != int(c["ts_first"]):
                    raise RuntimeError(f"unexpected first frame idx={fidx[0]} ts={fts[0]}")
                jpeg_bytes_cam = jpeg_save(frames[0], d / "frames" / cam / f"f0000_{int(fts[0])}.jpg")
                break
            except Exception as e:  # noqa: BLE001
                last_err = e
                time.sleep(2.0 * (attempt + 1))
            finally:
                rz.close()
        else:
            raise RuntimeError(f"{cam}: {last_err!r}") from last_err
        c["pairs"].append([int(ts[0]), int(fts[0]), 0])
        c["n_jpeg"] = int(c.get("n_jpeg", 0)) + 1
        c["jpeg_bytes"] = int(c.get("jpeg_bytes", 0)) + jpeg_bytes_cam
        added += 1
        jpeg_bytes += jpeg_bytes_cam
    meta["first_frame_cached"] = True
    tmp = d / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, separators=(",", ":")))
    os.replace(tmp, d / "meta.json")
    return {"added": added, "jpeg_bytes": jpeg_bytes, "net_bytes": int(_tnet.bytes)}


def fix_first_frames(args):
    """Bring already cached early-event clips up to date (see add_first_frame)."""
    avdi = physical_ai_av.PhysicalAIAVDatasetInterface(cache_dir=META_CACHE)
    ctx = Ctx(avdi)
    todo = []
    for split, clip_id, events, _cluster in load_jobs(args.splits):
        mp = CACHE / split / clip_id / "meta.json"
        if not any(e["event_start_timestamp"] < EARLY_US for e in events) or not mp.exists():
            continue
        if not json.loads(mp.read_text()).get("first_frame_cached"):
            todo.append((split, clip_id, [], ""))
    log.info("first-frame fix: %d early-event clips to update", len(todo))
    if not todo:
        return
    prefetch_sizes(ctx, todo)
    stats = {"ok": 0, "fail": 0, "net": 0}
    lock = threading.Lock()

    def one(job):
        split, clip_id = job[0], job[1]
        if STOP.is_set():
            return
        try:
            r = add_first_frame(ctx, split, clip_id)
        except Exception as e:  # noqa: BLE001
            with lock:
                stats["fail"] += 1
                with (CACHE / "failures.jsonl").open("a") as fj:
                    fj.write(json.dumps({"time": dt.datetime.now().isoformat(timespec="seconds"),
                                         "split": split, "clip_id": clip_id, "stage": "first_frame",
                                         "error": repr(e)}) + "\n")
                log.error("FAIL first-frame %s %s: %r", split, clip_id, e)
            return
        with lock:
            stats["ok"] += 1
            stats["net"] += r["net_bytes"]
            log.info("[%d/%d] first-frame %s %s +%d frames, net %.2f MB", stats["ok"] + stats["fail"],
                     len(todo), split, clip_id[:8], r["added"], r["net_bytes"] / 1e6)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(one, todo))
    log.info("first-frame fix finished: ok %d, failed %d, net %.1f MB", stats["ok"], stats["fail"],
             stats["net"] / 1e6)


# ----------------------------------------------------------------------------------------------
# job list, resume, progress
# ----------------------------------------------------------------------------------------------


def load_jobs(splits: list[str]):
    """[(split, clip_id, [event dict], cluster)] in processing order (test, val, train)."""
    frames = {}
    if "test" in splits:
        frames["test"] = pd.read_parquet(DATA / "ood_reasoning_test.parquet")
    if set(splits) - {"test"}:  # 12/3: read the train/val list only when asked, so a test-only run needs one file
        ood = pd.read_parquet(DATA / "ood_reasoning.parquet")
        frames.update(val=ood[ood["split"] == "val"], train=ood[ood["split"] == "train"])
    jobs = []
    for split in splits:
        for clip_id, row in frames[split].iterrows():
            if pd.isna(row["events"]):
                continue
            evs = json.loads(row["events"])
            seen, clean = set(), []
            for e in evs:
                ts = int(e["event_start_timestamp"])
                if ts in seen:
                    continue
                seen.add(ts)
                clean.append({"event_start_frame": int(e["event_start_frame"]), "event_start_timestamp": ts})
            if clean:
                jobs.append((split, str(clip_id), clean, str(row["event_cluster"])))
    return jobs


def is_done(split: str, clip_id: str, events: list[dict]) -> bool:
    p = CACHE / split / clip_id / "meta.json"
    try:
        m = json.loads(p.read_text())
    except Exception:  # noqa: BLE001
        return False
    have = {e["event_start_timestamp"] for e in m.get("events", [])}
    want = {e["event_start_timestamp"] for e in events}
    if any(t < EARLY_US for t in want) and not m.get("first_frame_cached"):
        return False
    return bool(m.get("complete")) and m.get("format") == FORMAT_VERSION and want <= have and \
        m.get("out_size_wh") == [CFG.width, CFG.height]


def dir_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def fmt_dur(s: float) -> str:
    s = int(max(0, s))
    return f"{s // 3600}h{(s % 3600) // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def write_manifest():
    """data/cache/manifest.csv: one row per cached event, with the t0 values the cache can serve."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from cached_loader import needs_padding, valid_t0s

    rows = []
    for split in ("test", "val", "train"):
        for p in sorted((CACHE / split).glob("*/meta.json")):
            m = json.loads(p.read_text())
            n_ok = sum(c["status"] == "ok" for c in m["cameras"].values())
            for i, e in enumerate(m["events"]):
                t0s = valid_t0s(m["clip_id"], e["event_start_timestamp"], split)
                n_pad = sum(needs_padding(m["clip_id"], t, split) for t in t0s)
                rows.append({
                    "split": split, "clip_id": m["clip_id"], "event_idx": i,
                    "event_start_frame": e["event_start_frame"],
                    "event_start_timestamp": e["event_start_timestamp"],
                    "event_cluster": m.get("event_cluster"), "n_cameras": n_ok,
                    "n_valid_t0": len(t0s), "n_t0_padded": n_pad, "t0_first_us": t0s[0] if t0s else None,
                    "t0_last_us": t0s[-1] if t0s else None,
                    "path": str(p.parent.relative_to(ROOT)),
                })
    df = pd.DataFrame(rows)
    df.to_csv(CACHE / "manifest.csv", index=False)
    return df


def print_status():
    jobs = load_jobs(["test", "val"])
    rows = {}
    for split, clip_id, events, _ in jobs:
        d = rows.setdefault(split, [0, 0, 0])
        d[0] += 1
        d[1] += len(events)
        if is_done(split, clip_id, events):
            d[2] += 1
    for split, (n, ne, done) in rows.items():
        print(f"{split}: {done}/{n} clips done ({ne} events total)")
    size = dir_bytes(CACHE)
    print(f"cache size: {size / 1e9:.2f} GB   free disk: {shutil.disk_usage(CACHE).free / 1e9:.1f} GB")
    pj = CACHE / "progress.json"
    if pj.exists():
        p = json.loads(pj.read_text())
        age = time.time() - p.get("updated_epoch", 0)
        print(f"run: {p.get('state')}  done this run {p.get('done_run')}/{p.get('todo_run')}  "
              f"failed {p.get('failed')}  eta {p.get('eta')}  (updated {fmt_dur(age)} ago)")
    fj = CACHE / "failures.jsonl"
    if fj.exists():
        print(f"failure records: {sum(1 for _ in fj.open())} (see {fj})")
    lg = CACHE / "log.txt"
    if lg.exists():
        print("--- last log lines")
        print("".join(lg.read_text().splitlines(keepends=True)[-4:]), end="")


# ----------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------


def setup_logging(verbose: bool):
    CACHE.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    log.setLevel(logging.DEBUG if verbose else logging.INFO)
    fh = logging.FileHandler(CACHE / "log.txt", mode="a")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(fh)
    log.addHandler(sh)
    av.logging.set_level(av.logging.PANIC)


def prefetch_sizes(ctx: Ctx, jobs):
    a = ctx.avdi
    paths = set()
    for _split, clip_id, _e, _c in jobs:
        chunk = int(a.get_clip_chunk(clip_id))
        for feat in ["egomotion", *CAMERAS]:
            paths.add(a.features.get_chunk_feature_filename(chunk, feat))
    paths = sorted(paths)
    for i in range(0, len(paths), 500):
        for info in a.api.get_paths_info(paths=paths[i : i + 500], expand=False, **a.repo_snapshot_info):
            if getattr(info, "size", None):
                ctx.sizes[info.path] = int(info.size)
    log.info("zip sizes known for %d/%d chunk files", len(ctx.sizes), len(paths))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=["test", "val"], choices=["test", "val", "train"])
    ap.add_argument("--only", nargs="+", help="restrict to these clip ids")
    ap.add_argument("--limit", type=int, help="process at most N clips (after resume filtering)")
    ap.add_argument("--workers", type=int, default=CFG.workers)
    ap.add_argument("--width", type=int, default=CFG.width)
    ap.add_argument("--height", type=int, default=CFG.height)
    ap.add_argument("--quality", type=int, default=CFG.quality)
    ap.add_argument("--max-gb", type=float, default=CFG.max_gb, help="stop when the cache reaches this size")
    ap.add_argument("--min-free-gb", type=float, default=CFG.min_free_gb)
    ap.add_argument("--no-sparse", action="store_true", help="always download whole mp4s")
    ap.add_argument("--nice", type=int, default=10)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--manifest", action="store_true", help="(re)write data/cache/manifest.csv and exit")
    ap.add_argument("--fix-first-frames", action="store_true",
                    help="add the first video frame to cached clips with early events, then exit")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    if args.status:
        print_status()
        return
    if args.manifest:
        df = write_manifest()
        print(f"wrote {CACHE / 'manifest.csv'}: {len(df)} events")
        return
    CFG.width, CFG.height, CFG.quality = args.width, args.height, args.quality
    CFG.workers, CFG.max_gb, CFG.min_free_gb = args.workers, args.max_gb, args.min_free_gb
    CFG.sparse = not args.no_sparse
    setup_logging(args.verbose)
    try:
        os.nice(args.nice)
    except OSError:
        pass
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: (log.warning("signal received; finishing in-flight clips"), STOP.set()))

    if args.fix_first_frames:
        fix_first_frames(args)
        return

    # stale temp dirs from a killed run
    for split in args.splits:
        for p in (CACHE / split).glob("*.tmp*") if (CACHE / split).exists() else []:
            shutil.rmtree(p, ignore_errors=True)

    t_start = time.time()
    log.info("start: splits=%s workers=%d out=%dx%d q%d sparse=%s", args.splits, CFG.workers,
             CFG.width, CFG.height, CFG.quality, CFG.sparse)
    avdi = physical_ai_av.PhysicalAIAVDatasetInterface(cache_dir=META_CACHE)
    ctx = Ctx(avdi)
    jobs_all = load_jobs(args.splits)
    if args.only:
        keep = set(args.only)
        jobs_all = [j for j in jobs_all if j[1] in keep]
    todo = [j for j in jobs_all if not is_done(j[0], j[1], j[2])]
    n_already = len(jobs_all) - len(todo)
    if args.limit:
        todo = todo[: args.limit]
    n_events = sum(len(j[2]) for j in jobs_all)
    log.info("clips: %d total (%d events), %d already done, %d to do this run", len(jobs_all), n_events,
             n_already, len(todo))
    if not todo:
        return
    prefetch_sizes(ctx, todo)

    base_bytes = dir_bytes(CACHE)
    state = {"done": 0, "failed": 0, "bytes": 0, "net": 0, "secs": 0.0}
    slock = threading.Lock()
    (CACHE / "failures.jsonl").touch()

    def write_progress(final=False):
        el = time.time() - t_start
        rate = state["done"] / el if state["done"] else 0
        left = len(todo) - state["done"] - state["failed"]
        eta = fmt_dur(left / rate) if rate and not final else "-"
        (CACHE / "progress.json").write_text(json.dumps({
            "state": "finished" if final else "running", "todo_run": len(todo), "done_run": state["done"],
            "failed": state["failed"], "eta": eta, "elapsed": fmt_dur(el), "updated_epoch": time.time(),
            "cache_gb": round((base_bytes + state["bytes"]) / 1e9, 3)}))
        return rate, left, eta

    def wait_for_space() -> bool:
        waited = 0
        while shutil.disk_usage(CACHE).free < CFG.min_free_gb * 1e9:
            if STOP.is_set() or waited >= 1800:
                return False
            log.warning("free disk %.1f GB < %.1f GB; pausing", shutil.disk_usage(CACHE).free / 1e9,
                        CFG.min_free_gb)
            time.sleep(30)
            waited += 30
        return True

    failed_jobs = []

    def work(idx_job):
        idx, (split, clip_id, events, cluster) = idx_job
        if STOP.is_set():
            return
        if (base_bytes + state["bytes"]) / 1e9 >= CFG.max_gb:
            log.error("cache reached %.1f GB cap; stopping", CFG.max_gb)
            STOP.set()
            return
        if not wait_for_space():
            log.error("disk space stayed below %.1f GB; stopping", CFG.min_free_gb)
            STOP.set()
            return
        try:
            r = process_clip(ctx, split, clip_id, events, cluster)
        except BaseException as e:  # noqa: BLE001
            with slock:
                state["failed"] += 1
                failed_jobs.append((split, clip_id, events, cluster))
                with (CACHE / "failures.jsonl").open("a") as fj:
                    fj.write(json.dumps({"time": dt.datetime.now().isoformat(timespec="seconds"),
                                         "split": split, "clip_id": clip_id, "error": repr(e),
                                         "trace": traceback.format_exc()[-1500:]}) + "\n")
                log.error("FAIL %s %s: %r", split, clip_id, e)
                write_progress()
            return
        with slock:
            state["done"] += 1
            state["bytes"] += r["jpeg_bytes"] + 200_000
            state["net"] += r["net_bytes"]
            state["secs"] += r["seconds"]
            rate, left, eta = write_progress()
            n_have = n_already + state["done"]
            proj = (base_bytes + state["bytes"]) / n_have * len(jobs_all) / 1e9 if n_have else 0
            log.info(
                "[%d/%d] %s %s ok cams=%d jpg=%d %.1fMB net=%.1fMB %.1fs (net %.1f dec %.1f enc %.1f) %s "
                "| run done %d fail %d | cache %.2fGB (proj all %.1fGB) | eta %s",
                idx + 1, len(todo), split, clip_id[:8], r["n_ok"], r["n_jpeg"], r["jpeg_bytes"] / 1e6,
                r["net_bytes"] / 1e6, r["seconds"], r["net"], r["dec"], r["enc"], ",".join(r["modes"]),
                state["done"], state["failed"], (base_bytes + state["bytes"]) / 1e9, proj, eta)

    with ThreadPoolExecutor(max_workers=CFG.workers) as ex:
        list(ex.map(work, list(enumerate(todo))))
    if failed_jobs and not STOP.is_set():
        retry = list(failed_jobs)
        failed_jobs.clear()
        log.info("retry pass for %d failed clips (after 60 s)", len(retry))
        time.sleep(60)
        with slock:
            state["failed"] -= len(retry)  # counted again below if they fail again
        with ThreadPoolExecutor(max_workers=min(CFG.workers, 4)) as ex:
            list(ex.map(work, list(enumerate(retry))))
    rate, left, eta = write_progress(final=True)
    try:
        write_manifest()
    except Exception as e:  # noqa: BLE001
        log.warning("manifest not written: %r", e)
    log.info("finished: done %d, failed %d, not attempted %d, net %.2f GB, cache now %.2f GB, %s",
             state["done"], state["failed"], left, state["net"] / 1e9, dir_bytes(CACHE) / 1e9,
             fmt_dur(time.time() - t_start))


if __name__ == "__main__":
    main()

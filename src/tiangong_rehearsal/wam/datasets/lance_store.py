"""Pinned Lance step, episode and compressed-media tables for WAM pretraining."""

import argparse
from bisect import bisect_right
from contextlib import contextmanager
from itertools import chain
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from uuid import uuid4

import av
import lance
import numpy as np
import pyarrow as pa
from safetensors.torch import load, load_file, save
import torch

from ...tracking.asset import sha
from ..reference import control_joints
from .manifest import Normalization
from .subtask_keyframe import bind_subtask


CHUNK_BYTES = 8 << 20
STEP_SCHEMA = pa.schema(
    [
        ("state_ns", pa.int64()),
        ("state", pa.list_(pa.float32(), 104)),
        ("prev_action", pa.list_(pa.float32(), 29)),
        ("motion_ok", pa.bool_()),
        ("robot_motion_ok", pa.bool_()),
    ]
)
EPISODE_SCHEMA = pa.schema([("record", pa.string()), ("aux", pa.large_binary())])
MEDIA_SCHEMA = pa.schema([("sha256", pa.string()), ("chunk", pa.int32()), ("encoded_bytes", pa.binary())])


@contextmanager
def _lock(path):
    with path.open("a+b") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        yield


def eligible_runs(raw, rec, grid, stride):
    state, image, frames = (raw[k].numpy() for k in ("state_ns", "image_ns", "frame_ns"))
    for clock in (state, image, frames):
        if clock.dtype != np.int64 or not len(clock) or (np.diff(clock) <= 0).any():
            raise ValueError("Invalid capture clock")
    if (np.diff(state) != grid.dt_ns).any() or not raw["view_mask"].any():
        raise ValueError("Invalid control grid or no active camera")
    if len(state) < 10:
        return []
    rows = np.arange(9, len(state), stride)
    ns = state[rows]
    vis_dt = grid.dt_vis_ms * 1_000_000
    past = ns[:, None] + np.arange(1 - grid.history, 1) * vis_dt
    indices = np.searchsorted(image, past, side="right") - 1
    good = (
        (indices >= 0).all(1)
        & (np.diff(indices, axis=1) > 0).all(1)
        & ((past - image[indices]) < vis_dt).all(1)
        & (ns >= frames[0])
        & (ns <= frames[-1])
    )
    if rec.get("state_source") == "retargeted":
        invalid = np.r_[0, np.cumsum(~raw["motion_ok"].numpy())]
        good &= invalid[rows + 1] == invalid[rows - 9]
    first = rec.get("source_first_frame", 0)
    steps = [s for s in rec["occurrences"] if s["kind"] == "subtask" and s["boundary_frame"] is not None]
    if steps:
        bind_subtask(int(frames[steps[0]["start_frame"] - first]), frames, steps, first, grid.done_ns)
        labeled = np.zeros(len(rows), bool)
        for s in steps:
            a, b = s["start_frame"] - first, s["end_frame_exclusive"] - first
            labeled |= (ns >= frames[a]) & ((ns < frames[b]) if b < len(frames) else True)
        good &= labeled
    starts = np.flatnonzero(good & ~np.r_[False, good[:-1]])
    stops = np.flatnonzero(good & ~np.r_[good[1:], False]) + 1
    return [[int(ns[a]), int(b - a)] for a, b in zip(starts, stops, strict=True)]


class AnchorIndex:
    """Index eligible intervals by prefix sums, including per-modality sampler offsets."""

    def __init__(self, episodes, split, spacing):
        self.records, self.ends, self.groups = [], [], {}
        self.spacing = spacing
        for rec in episodes:
            if rec["split"] != split:
                continue
            for ns, length in rec["runs"]:
                begin = len(self)
                self.records.append((rec, ns))
                self.ends.append(begin + length)
                self.groups.setdefault(rec["modality"], RangeIndex()).add(begin, length)

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def __getitem__(self, i):
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(i)
        j = bisect_right(self.ends, i)
        rec, ns = self.records[j]
        return rec, ns + self.spacing * (i - (self.ends[j - 1] if j else 0))


class RangeIndex:
    def __init__(self):
        self.segments, self.ends = [], []

    def add(self, start, length):
        self.segments.append(start)
        self.ends.append(len(self) + length)

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def __getitem__(self, i):
        j = bisect_right(self.ends, i)
        return self.segments[j] + i - (self.ends[j - 1] if j else 0)


def _step_batch(raw):
    columns = []
    for field in STEP_SCHEMA:
        x = raw[field.name].numpy()
        if pa.types.is_fixed_size_list(field.type):
            if x.shape != (len(raw["state_ns"]), field.type.list_size) or not np.isfinite(x).all():
                raise ValueError(f"Invalid {field.name} tensor")
            a = pa.FixedSizeListArray.from_arrays(pa.array(x.ravel(), type=field.type.value_type), field.type.list_size)
        else:
            a = pa.array(x, type=field.type)
        columns.append(a)
    return pa.RecordBatch.from_arrays(columns, schema=STEP_SCHEMA)


def write_store(episodes, directory, stats, grid, stride=1, provenance=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if stride < 1:
        raise ValueError("Anchor stride must be positive")
    stats_sha = sha(stats)
    Normalization.read(stats, stats_sha)
    with _lock(directory / ".writer.lock"):
        # A failed write only creates unpublished Lance versions. Prior commits keep their pinned versions.
        store_file = directory / "store.id"
        if not store_file.exists():
            store_file.write_text(uuid4().hex)
        store = store_file.read_text()
        versions = {}

        def write(name, batches, schema, update="overwrite"):
            path = directory / (name + ".lance")
            reader = pa.RecordBatchReader.from_batches(schema, batches)
            ds = lance.write_dataset(
                reader,
                str(path),
                mode=update if path.exists() else "create",
                schema=schema,
                max_rows_per_file=128 if name == "media" else 262144,
                max_rows_per_group=4 if name == "media" else 1024,
            )
            versions[name] = ds.version

        media, new_media, media_rows, ids, splits = {}, {}, {}, set(), {}
        media_path = directory / "media.lance"
        existing_rows = 0
        if media_path.exists():
            previous = lance.dataset(str(media_path))
            versions["media"] = previous.version
            for batch in previous.to_batches(columns=["sha256", "chunk"], scan_in_order=True):
                starts = np.flatnonzero(batch["chunk"].to_numpy() == 0)
                for i in starts:
                    media_rows[batch["sha256"][int(i)].as_py()] = existing_rows + int(i)
                existing_rows += len(batch)
        # Stream episode metadata through an Arrow IPC spool while Lance consumes step batches.
        spool = directory / (uuid4().hex + ".arrow")

        def steps(writer):
            offset, media_offset = 0, existing_rows
            for rec, raw, files in episodes:
                runs = eligible_runs(raw, rec, grid, stride)
                if not runs:
                    continue
                if rec["episode_id"] in ids or not rec["task"].strip():
                    raise ValueError("Duplicate episode or missing global instruction")
                if rec["modality"] not in ("human_ego", "robot", "smpl", "teleop"):
                    raise ValueError(f"Unsupported episode modality {rec['modality']}")
                ids.add(rec["episode_id"])
                for key in (rec["source_id"], rec["sha256"]):
                    if splits.setdefault(key, rec["split"]) != rec["split"]:
                        raise ValueError("A source recording appears in more than one split")
                if len(files) != len(raw["view_mask"]) or raw["image_pts"].shape != (len(files), len(raw["image_ns"])):
                    raise ValueError("Camera slots or presentation timestamps differ")
                pts = raw["image_pts"]
                if pts.dtype != torch.int64 or (pts[raw["view_mask"]].diff(dim=1) <= 0).any():
                    raise ValueError("Active camera presentation timestamps must increase")
                cameras = []
                for slot, source in enumerate(files):
                    if not raw["view_mask"][slot]:
                        cameras.append(None)
                        continue
                    if source is None:
                        raise ValueError("An active camera is missing its original video")
                    source = Path(source).resolve()
                    if source not in media:
                        digest = sha(source)
                        with av.open(str(source)) as container:
                            video = container.streams.video[0]
                            height, width = video.height, video.width
                        nbytes = source.stat().st_size
                        count = (nbytes + CHUNK_BYTES - 1) // CHUNK_BYTES
                        if digest not in media_rows:
                            media_rows[digest] = media_offset
                            new_media[digest] = source
                            media_offset += count
                        media[source] = dict(
                            sha256=digest, row=media_rows[digest], count=count, nbytes=nbytes, height=height, width=width
                        )
                    cameras.append(media[source])
                sizes = {(c["height"], c["width"]) for c in cameras if c is not None}
                if len(sizes) != 1:
                    raise ValueError("Camera slots must share a spatial grid")
                height, width = sizes.pop()
                cameras = [c if c is not None else dict(height=height, width=width) for c in cameras]
                if "images" in raw:
                    raise ValueError("Supply original media and low-dimensional steps separately")
                aux = {k: v.to("cpu", copy=True).contiguous() for k, v in raw.items() if k not in STEP_SCHEMA.names}
                record = dict(rec, steps=[offset, len(raw["state_ns"])], cameras=cameras, runs=runs)
                writer.write_batch(
                    pa.RecordBatch.from_pylist([dict(record=json.dumps(record), aux=save(aux))], EPISODE_SCHEMA)
                )
                offset += len(raw["state_ns"])
                yield _step_batch(raw)
            if not ids:
                raise ValueError("No eligible episodes")

        def chunks():
            for digest, source in new_media.items():
                checked = hashlib.sha256()
                with source.open("rb") as f:
                    i = 0
                    while chunk := f.read(CHUNK_BYTES):
                        checked.update(chunk)
                        yield pa.RecordBatch.from_pylist(
                            [dict(sha256=digest, chunk=i, encoded_bytes=chunk)], MEDIA_SCHEMA
                        )
                        i += 1
                if checked.hexdigest() != digest:
                    raise ValueError("Compressed video changed during publication")

        try:
            with pa.OSFile(str(spool), "wb") as dest, pa.ipc.new_file(dest, EPISODE_SCHEMA) as writer:
                write("steps", steps(writer), STEP_SCHEMA)
            with pa.memory_map(str(spool)) as src:
                reader = pa.ipc.open_file(src)
                write("episodes", (reader.get_batch(i) for i in range(reader.num_record_batches)), EPISODE_SCHEMA)
            if new_media:
                write("media", chunks(), MEDIA_SCHEMA, update="append")
        finally:
            spool.unlink(missing_ok=True)
        stats_path = directory / (stats_sha + ".json")
        stats_bytes = Path(stats).read_bytes()
        if hashlib.sha256(stats_bytes).hexdigest() != stats_sha:
            raise ValueError("Normalization statistics changed during publication")
        if not stats_path.exists():
            stats_tmp = directory / (uuid4().hex + ".tmp")
            stats_tmp.write_bytes(stats_bytes)
            os.replace(stats_tmp, stats_path)
        commit = dict(
            schema_version=2,
            format="tiangong_wam_lance",
            store_id=store,
            tables=versions,
            norm_stats_sha256=stats_sha,
            norm_stats=stats_path.name,
            drive_names=control_joints(),
            anchor_spacing_ns=grid.dt_ns * stride,
            history=[grid.history, grid.dt_vis_ms, grid.dt_ns],
            provenance=provenance or {},
        )
        payload = json.dumps(commit, sort_keys=True).encode()
        digest = hashlib.sha256(payload).hexdigest()
        (directory / (digest + ".json")).write_bytes(payload)
        tmp = directory / (uuid4().hex + ".tmp")
        tmp.write_bytes(payload)
        os.replace(tmp, directory / "snapshot.json")
        return directory / (digest + ".json"), digest


class LanceSnapshot:
    def __init__(self, path, digest, commit, media_cache=None):
        self.path, self.sha256, self.verified = Path(path), digest, set()
        root = self.path.parent
        if (
            tuple(commit["drive_names"]) != control_joints()
            or commit["store_id"] != (root / "store.id").read_text()
            or commit["format"] != "tiangong_wam_lance"
        ):
            raise ValueError("Invalid Lance snapshot identity or drive order")
        self.tables = {
            k: lance.dataset(str(root / (k + ".lance")), version=commit["tables"][k])
            for k in ("steps", "episodes", "media")
        }
        self.commit = commit
        self.episodes = [
            json.loads(s) | {"episode_row": i}
            for i, s in enumerate(self.tables["episodes"].to_table(columns=["record"])["record"].to_pylist())
        ]
        cache_root = Path(media_cache or os.getenv("WAM_MEDIA_CACHE", Path.home() / ".cache/tiangong-wam/media"))
        self.cache = cache_root / "wam-lance-v1"
        self.cache_bytes = int(os.getenv("WAM_MEDIA_CACHE_BYTES", 64 << 30))
        if self.cache_bytes <= 0:
            raise ValueError("WAM_MEDIA_CACHE_BYTES must be positive")
        self.cache.mkdir(parents=True, exist_ok=True)

    def read_episode(self, rec):
        ds = self.tables["steps"]
        start, count = rec["steps"]
        table = ds.take(range(start, start + count)).combine_chunks()
        raw = {}
        for field in STEP_SCHEMA:
            col = table[field.name].chunk(0)
            if pa.types.is_fixed_size_list(field.type):
                arr = col.flatten().to_numpy(zero_copy_only=False).reshape(count, field.type.list_size)
            else:
                arr = col.to_numpy(zero_copy_only=False)
            raw[field.name] = torch.from_numpy(arr.copy())
        aux = self.tables["episodes"].take([rec["episode_row"]], columns=["aux"])["aux"][0].as_py()
        return raw | load(aux)

    def _make_space(self, incoming):
        files = [(p.stat(), p) for p in self.cache.glob("[0-9a-f]" * 64 + ".mp4")]
        used = sum(st.st_size for st, _ in files)
        needed = max(used + incoming - self.cache_bytes, incoming - shutil.disk_usage(self.cache).free)
        for st, p in sorted(files, key=lambda item: item[0].st_mtime_ns):
            if needed <= 0:
                break
            p.unlink()
            self.verified.discard(p)
            needed -= st.st_size

    def open_media(self, cam):
        digest = cam["sha256"]
        if not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("Invalid compressed media digest")
        dest = self.cache / (digest + ".mp4")
        if dest in self.verified:
            try:
                f = dest.open("rb")
                os.utime(f.fileno(), None)
                return f
            except FileNotFoundError:
                self.verified.discard(dest)
        with _lock(self.cache / ".staging.lock"):
            if not dest.exists() or sha(dest) != digest:
                self._make_space(cam.get("nbytes", cam["count"] * CHUNK_BYTES))
                tmp = dest.with_suffix("." + uuid4().hex + ".tmp")
                try:
                    h = hashlib.sha256()
                    with tmp.open("wb") as f:
                        for i in range(cam["count"]):
                            row = self.tables["media"].take([cam["row"] + i]).to_pylist()[0]
                            if row["sha256"] != digest or row["chunk"] != i:
                                raise ValueError("Media chunks differ from pinned camera")
                            f.write(row["encoded_bytes"])
                            h.update(row["encoded_bytes"])
                    if h.hexdigest() != digest:
                        raise ValueError("Compressed media checksum mismatch")
                    os.replace(tmp, dest)
                finally:
                    tmp.unlink(missing_ok=True)
            # POSIX keeps an open descriptor readable even if another rank evicts its directory entry.
            f = dest.open("rb")
            os.utime(f.fileno(), None)
            self.verified.add(dest)
            return f

    def read_images(self, rec, raw, rows):
        slots = []
        for i, cam in enumerate(rec["cameras"]):
            if not raw["view_mask"][i]:
                slots.append(torch.zeros(len(rows), 3, cam["height"], cam["width"], dtype=torch.uint8))
                continue
            pts = raw["image_pts"][i, rows].tolist()
            wanted, frames = set(pts), {}
            with self.open_media(cam) as media, av.open(media) as container:
                stream = container.streams.video[0]
                container.seek(min(pts), stream=stream, backward=True, any_frame=False)
                for frame in container.decode(stream):
                    if frame.pts in wanted:
                        frames[frame.pts] = torch.from_numpy(frame.to_ndarray(format="rgb24")).permute(2, 0, 1)
                        if len(frames) == len(wanted):
                            break
                    if frame.pts > max(pts):
                        break
            if frames.keys() != wanted:
                raise ValueError("A requested presentation timestamp is absent from the original video")
            slots.append(torch.stack([frames[t] for t in pts]))
        return torch.stack(slots)


def catalog_episodes(catalog):
    """Catalog of original videos plus small sensor/annotation files, including measured robot data."""
    path = Path(catalog)
    for entry in json.loads(path.read_text())["episodes"]:
        rec = entry.copy()
        sensors = path.parent / rec.pop("path")
        if sha(sensors) != rec["sha256"]:
            raise ValueError(f"Sensor checksum mismatch: {sensors}")
        files = [path.parent / p if p is not None else None for p in rec.pop("media")]
        rec.setdefault("source_id", rec["episode_id"])
        raw = load_file(str(sensors))
        raw.setdefault("robot_motion_ok", raw["motion_ok"])
        yield rec, raw, files


def main():
    from ..configs.schema import load_wam_config
    from .retarget import human_episodes

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retarget-manifest", type=Path)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--config", required=True)
    parser.add_argument("--stats", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--stride-ticks", type=int, default=1)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    grid = load_wam_config(args.config).grid
    records, provenance = [], {}
    if not (args.retarget_manifest or args.catalog):
        parser.error("Supply a retarget manifest, a compressed-media catalog, or both")
    if args.retarget_manifest:
        if not args.annotations:
            parser.error("--retarget-manifest requires --annotations")
        records.append(human_episodes(args.retarget_manifest, args.annotations, grid, args.limit))
        provenance.update(retarget=sha(args.retarget_manifest), annotations=sha(args.annotations))
    if args.catalog:
        records.append(catalog_episodes(args.catalog))
        provenance["catalog"] = sha(args.catalog)
    path, digest = write_store(chain.from_iterable(records), args.out, args.stats, grid, args.stride_ticks, provenance)
    print(
        json.dumps(
            dict(
                manifest=str(path),
                manifest_sha256=digest,
                norm_stats=str(path.parent / (sha(args.stats) + ".json")),
                norm_stats_sha256=sha(args.stats),
            )
        )
    )


if __name__ == "__main__":
    main()

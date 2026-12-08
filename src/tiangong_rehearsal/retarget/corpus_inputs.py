"""Prepare complete Human-1M recordings and their MP4 clocks for offline workers."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import json
import multiprocessing
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .pipeline import save
from .segments import Recording, recording_columns, recording_from_table
from .v01 import file_hash
from .video_clock import EpisodeVideoClock, episode_clock


def input_file(directory, source_id):
    if Path(source_id).name != source_id:
        raise ValueError(f"Invalid episode ID {source_id!r}")
    return directory / "inputs" / source_id[-2:] / f"{source_id}.npz"


def inventory(release, manifest, directory):
    catalog = json.loads(manifest.read_bytes())
    episodes = []
    seen = set()
    for group in catalog["shards"]:
        shard = release / group["path"]
        info = json.loads((shard / "meta/info.json").read_bytes())
        count = frames = 0
        for path in sorted((shard / "meta/episodes").rglob("*.parquet")):
            columns = ["episode_index", "episode_id", "length", "data/chunk_index", "data/file_index"]
            for row in pq.ParquetFile(path).read(columns=columns).to_pylist():
                name, n = row["episode_id"], int(row["length"])
                if name in seen or n <= 0:
                    raise ValueError(f"Duplicate or empty source {name}")
                seen.add(name)
                file = info["data_path"].format(chunk_index=row["data/chunk_index"], file_index=row["data/file_index"])
                episodes.append(dict(source=name, episode=int(row["episode_index"]), frames=n, shard=group["path"], data_file=file))
                frames += n
                count += 1
        if (count, frames, info["fps"]) != (group["episodes"], group["frames"], group["fps"]) or info["fps"] != 30:
            raise ValueError(f"Shard totals differ from download manifest: {shard}")
    total = sum(x["frames"] for x in episodes)
    if len(episodes) != catalog["episodes"] or not np.isclose(total / 108000, catalog["hours"], rtol=0, atol=1.e-8):
        raise ValueError("Corpus duration or episode count differs from the download manifest")
    for file in catalog["files"]:
        path = release / file["path"]
        if path.stat().st_size != file["size"]:
            raise ValueError(f"Source size mismatch: {path}")
    result = dict(release=str(release), source_manifest_sha256=file_hash(manifest), frames=total,
                  fps=30, hours=total/108000, shards=len(catalog["shards"]), episodes=episodes)
    path = directory/"sources.json"
    if path.exists():
        if json.loads(path.read_bytes()) != result:
            raise ValueError(f"Different corpus already present in {directory}")
    else:
        save(path, **result)
    return result


@lru_cache(maxsize=2)
def shard_metadata(shard):
    info = json.loads((shard / "meta/info.json").read_bytes())
    cameras = [n for n in ("observation.images.main", "observation.images.main_left",
                            "observation.images.head", "observation.images.head_left") if (shard / "videos" / n).is_dir()]
    rows = {}
    for p in sorted((shard / "meta/episodes").rglob("*.parquet")):
        for row in pq.ParquetFile(p).read().to_pylist():
            number = row["episode_index"]
            if number in rows:
                raise ValueError(f"Duplicate episode index {number} in {shard}")
            rows[number] = row
    return info, cameras, rows


def load_input(path, item):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(z["meta"].item())
        rec = Recording(*(z[k] for k in ("timestamp_ns", "frame_index", "rotation", "position", "hands", "valid")), meta)
        clock = EpisodeVideoClock(int(z["ordinal"]), int(rec.frame_index[0]), z["ticks"], int(z["num"]), int(z["den"]))
        if (meta["episode_id"], meta["episode_index"], len(rec.frame_index)) != (item["source"], item["episode"], item["frames"]):
            raise ValueError(f"Wrong recording in {path}")
        if z["fingerprint"].item() != rec.fingerprint() or len(clock.ticks) != item["frames"]+1 or np.any(np.diff(clock.ticks)<=0):
            raise ValueError(f"Invalid recording or video clock in {path}")
        return rec, clock


def pack_group(directory, release, group):
    remaining = []
    for item in group:
        path = input_file(directory, item["source"])
        if path.exists():
            load_input(path, item)
        else:
            remaining.append(item)
    if not remaining:
        return len(group)
    shard = release/group[0]["shard"]
    info, cameras, rows = shard_metadata(shard)
    parquet = pq.ParquetFile(shard/group[0]["data_file"])
    table = parquet.read(columns=["episode_index", *recording_columns(parquet.schema_arrow.names)], use_threads=False)
    numbers = table["episode_index"].to_numpy()
    for item in remaining:
        episode = item["episode"]
        idx = np.flatnonzero(numbers == episode)
        if len(idx) != item["frames"]:
            raise ValueError(f"Incorrect frame count for {item['source']}")
        subset = table.slice(int(idx[0]), len(idx)) if idx[-1]-idx[0]+1 == len(idx) else table.take(idx)
        rec = recording_from_table(shard, episode, info, rows[episode], cameras, subset)
        clock = episode_clock(rec.meta, rec.frame_index[0])
        path = input_file(directory, item["source"])
        path.parent.mkdir(parents=True, exist_ok=True)
        save(path, timestamp_ns=rec.timestamp_ns, frame_index=rec.frame_index, rotation=rec.rotation,
             position=rec.position, hands=rec.hands, valid=rec.valid, meta=json.dumps(rec.meta),
             ordinal=clock.first_ordinal, ticks=clock.ticks, num=clock.numerator, den=clock.denominator,
             fingerprint=rec.fingerprint())
    return len(group)


def prepare(args):
    directory, release = args.out.resolve(), args.release.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    index = inventory(release, args.manifest.resolve(), directory)
    groups = defaultdict(list)
    for item in index["episodes"]:
        groups[item["shard"], item["data_file"]].append(item)
    done = 0
    print(f"Verified {len(index['episodes'])} sources, {index['frames']} frames, {len(groups)} frame tables", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        work = [pool.submit(pack_group, directory, release, group) for group in groups.values()]
        for future in as_completed(work):
            done += future.result()
            save(directory/"preparation.json", completed=done, total=len(index["episodes"]))
    if done != len(index["episodes"]):
        raise RuntimeError("Incomplete source preparation")
    save(directory/"inputs-complete.json", sources=done, frames=index["frames"], inventory_sha256=file_hash(directory/"sources.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--release", required=True, type=Path)
    cli.add_argument("--manifest", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--workers", default=4, type=int)
    prepare(cli.parse_args())

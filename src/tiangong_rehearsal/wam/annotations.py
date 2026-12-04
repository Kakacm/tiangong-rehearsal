"""Join official language occurrences to original camera frames and verified Tiangong motion."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from tiangong_rehearsal.retarget.pipeline import save
from tiangong_rehearsal.retarget.v01 import file_hash


def read_json(path):
    return json.loads(path.read_text())


def normalized(text):
    return " ".join((text or "").casefold().strip().rstrip(".!").split())


def bind_occurrences(rows, timestamps, frame_index, frame_labels, task, motion_ok, video_start):
    """Use half-open intervals on the raw capture clock. Retain repeated occurrences and missing supervision."""
    result = []
    detailed_frames = np.zeros(len(timestamps), bool)
    for row in sorted(rows, key=lambda x: (x["timestamp_start"], x["timestamp_end"], x["subtask_index"])):
        start, end = float(row["timestamp_start"]), float(row["timestamp_end"])
        if not np.isfinite([start, end]).all() or start > end:
            raise ValueError("invalid subtask timestamps")
        a, b = np.searchsorted(timestamps, [start, end])
        label = normalized(row["subtask"])
        if label in {"", "idle", "none", "unknown", "n/a"}:
            kind = "idle_or_missing"
        elif label == normalized(task):
            kind = "episode_description"
        else:
            kind = "subtask"
        has_frame = b > a
        first = int(frame_index[0])
        step = dict(subtask_index=int(row["subtask_index"]), text=row["subtask"], source_id=row.get("source_id"),
                    kind=kind, start_s=start, end_s=end, start_frame=first+int(a), end_frame_exclusive=first+int(b),
                    boundary_frame=None, video_frame=None, motion_ok=False, boundary_label_matches=False,
                    frame_id_mismatches=int(np.count_nonzero(frame_labels[a:b] != row["subtask_index"])))
        if has_frame:
            step.update(boundary_frame=int(frame_index[b-1]), video_frame=int(video_start+b-1),
                        motion_ok=bool(motion_ok[b-1]), boundary_label_matches=bool(frame_labels[b-1]==row["subtask_index"]))
            if kind == "subtask":
                detailed_frames[a:b] = True
        result.append(step)
    return result, detailed_frames


def motion_frames(folder, report, frame_index, timestamps):
    """Keep the published training masks and verify their raw frame and video clocks."""
    n = len(frame_index)
    ok = np.zeros(n, bool)
    ns = np.rint(timestamps.astype(np.float64)*1e9).astype(np.int64)
    start = report["video_binding"]["start_frame"]
    for seg in report["segments"]:
        if not seg["training_gate"]["usable_frames"]:
            continue
        path = folder/seg["archive"]
        if file_hash(path) != seg["archive_sha256"]:
            raise ValueError(f"retarget archive changed: {path}")
        a, b = np.searchsorted(frame_index, [seg["start_frame"], seg["end_frame_exclusive"]])
        with np.load(path, allow_pickle=False) as z:
            if (not np.array_equal(z["frame_index"], frame_index[a:b])
                    or not np.array_equal(z["timestamp_ns"], ns[a:b])
                    or not np.array_equal(z["head_video_frame_index"], np.arange(start+a, start+b))):
                raise ValueError(f"retarget and raw clocks differ: {path}")
            ok[a:b] = z["robot_action_ok"]
    if int(ok.sum()) != report["usable_frames"]:
        raise ValueError(f"inconsistent episode mask: {folder}")
    return ok


def scan_shard(root, entries, run, hashes, splits):
    meta = root/"meta"
    info = read_json(meta/"info.json")
    wanted = {e["episode"]:e for e in entries}
    tasks, subtasks, files = {}, defaultdict(list), defaultdict(list)
    for path in sorted(meta.rglob("tasks.parquet")):
        for row in pq.read_table(path).to_pylist():
            k, v = row["task_index"], row["task"]
            if k in tasks and tasks[k] != v:
                raise ValueError(f"ambiguous task index {k} in {root}")
            tasks[k] = v
    for path in sorted(meta.rglob("subtasks.parquet")):
        for row in pq.read_table(path, filters=[("episode_index","in",list(wanted))]).to_pylist():
            subtasks[row["episode_index"]].append(row)
    for e in entries:
        name = info["data_path"].format(chunk_index=e["data_chunk"], file_index=e["data_file"])
        files[name].append(e["episode"])
    episodes = []
    for name, indices in files.items():
        fields = ["episode_index","frame_index","timestamp","task_index","subtask_index"]
        table = pq.read_table(root/name, columns=fields, filters=[("episode_index","in",indices)])
        ids, frames, times, task_ids, step_ids = (table[k].to_numpy() for k in fields)
        for idx in indices:
            e = wanted[idx]
            ident = e["episode_id"]
            select = np.flatnonzero(ids==idx)
            select = select[np.argsort(frames[select], kind="stable")]
            f, t, keys = frames[select], times[select].astype(np.float64), np.unique(task_ids[select])
            if (not len(f) or len(f)!=e["frames"] or np.any(np.diff(f)!=1)
                    or not np.isfinite(t).all() or np.any(np.diff(t)<=0) or len(keys)!=1):
                raise ValueError(f"inconsistent source rows for {ident}")
            task = tasks.get(int(keys[0]))
            if not normalized(task):
                raise ValueError(f"missing T1 instruction for {ident}")
            path = run/"motion"/ident/"segments.json"
            digest = file_hash(path)
            if digest!=hashes[ident]["motion_report_sha256"]:
                raise ValueError(f"retarget report changed: {path}")
            report = read_json(path)
            source, video = report["source"], report["video_binding"]
            if ((source["shard"],source["episode_id"],source["episode_index"],source["source_frames"]) !=
                    (str(root),ident,idx,len(f)) or video["end_frame_exclusive"]-video["start_frame"]!=len(f)):
                raise ValueError(f"source episode or video interval differs for {ident}")
            ok = motion_frames(path.parent, report, f, t)
            steps, labeled = bind_occurrences(subtasks[idx], t, f, step_ids[select], task, ok, video["start_frame"])
            meaningful = [s for s in steps if s["kind"]=="subtask" and s["boundary_frame"] is not None]
            multi = len({normalized(s["text"]) for s in meaningful}) >= 2
            episodes.append(dict(episode_id=ident, episode_index=idx, shard=str(root), vendor=e["vendor"],
                split=splits[ident], task=task, task_index=int(keys[0]), frames=len(f), source_first_frame=int(f[0]),
                report=str(path.relative_to(run)), report_sha256=digest, head_video=source["head_video"]["path"],
                video_start_frame=video["start_frame"], usable_frames=int(ok.sum()), has_distinct_subtasks=multi,
                detailed_frames=int(labeled.sum()), detailed_motion_frames=int((labeled & ok).sum()), occurrences=steps))
    return episodes


def build_index(run, out, workers=4):
    run = Path(run).resolve()
    out = Path(out)
    selected = read_json(run/"selection.json")["episodes"]
    training = run/"training.json"
    splits = read_json(training)["source_splits"]
    hashes = read_json(run/"checks/delivery_hashes.json")["episodes"]
    by_shard = defaultdict(list)
    for e in selected:
        by_shard[Path(e["shard"])].append(e)
    def scan(path):
        return scan_shard(path, by_shard[path], run, hashes, splits)
    with ThreadPoolExecutor(workers) as pool:
        episodes = sorted((e for batch in pool.map(scan, sorted(by_shard)) for e in batch), key=lambda e:e["episode_id"])
    ids = [e["episode_id"] for e in episodes]
    if len(set(ids))!=len(selected) or set(ids)!=set(splits):
        raise ValueError("language index differs from the frozen episode selection")
    total, vendors = Counter(), defaultdict(Counter)
    for e in episodes:
        valid = [s for s in e["occurrences"] if s["kind"]=="subtask" and s["boundary_frame"] is not None]
        counts = dict(episodes=1, raw_frames=e["frames"], robot_frames=e["usable_frames"],
            multi_step_episodes=int(e["has_distinct_subtasks"]), detailed_occurrences=len(valid),
            detailed_frames=e["detailed_frames"], detailed_motion_frames=e["detailed_motion_frames"],
            motion_boundaries=sum(s["motion_ok"] for s in valid),
            concordant_motion_boundaries=sum(s["motion_ok"] and s["boundary_label_matches"] for s in valid),
            boundary_label_mismatches=sum(not s["boundary_label_matches"] for s in valid))
        total.update(counts)
        vendors[e["vendor"]].update(counts)
    out.parent.mkdir(parents=True, exist_ok=True)
    save(out, format="tiangong_wam_annotations_v1", retarget_root=str(run), training_sha256=file_hash(training),
         selection_sha256=file_hash(run/"selection.json"), counts=total, vendors=vendors, episodes=episodes)
    return total


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(build_index(args.run,args.out,args.workers),indent=2))

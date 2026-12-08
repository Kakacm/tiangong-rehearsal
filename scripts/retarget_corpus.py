#!/usr/bin/env python3
"""Retarget a verified Human-1M inventory, resuming from per-episode receipts."""
import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime, timezone
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import time
import traceback
from types import SimpleNamespace

from tiangong_rehearsal import paths
from tiangong_rehearsal.retarget.corpus_inputs import input_file, load_input
from tiangong_rehearsal.retarget.head import DEFAULT_ROBOT_HEAD
from tiangong_rehearsal.retarget.kinematics import DEFAULT_MODEL, DEFAULT_STANCE
from tiangong_rehearsal.retarget.motion_limits import PROFILE
from tiangong_rehearsal.retarget.pipeline import save
from tiangong_rehearsal.retarget.v01 import file_hash, json_hash, run_v01
from tiangong_rehearsal.retarget.v01_dataset import build_v01_set, load_segment


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def receipt_path(out, name):
    return out / "receipts" / name[-2:] / (name + ".json")


def process_episode(item, release, inputs, out, acceleration):
    name = item["source"]
    rec, clock = load_input(input_file(inputs, name), item)
    folder = out / "motion" / name
    args = SimpleNamespace(shard=release/item["shard"], episode=item["episode"], out=folder,
                           model=DEFAULT_MODEL, stance=str(DEFAULT_STANCE), robot_head=DEFAULT_ROBOT_HEAD,
                           neck_urdf=None, head_pitch_range_deg=None, whole_episode=False, diagnostic_only=False,
                           dex_root=paths.DEX_RETARGET, arm_acceleration_rad_s2=acceleration)
    report = run_v01(args, recording=rec, video_clock=clock)
    if (report["input_sha256"] != rec.fingerprint() or report["source"]["episode_id"] != name
            or report["motion_profile"] != PROFILE or report["config_sha256"] != json_hash(report["configuration"])):
        raise ValueError(f"Output provenance mismatch for {name}")
    if report["segments"] and file_hash(folder/report["model"]) != report["model_sha256"]:
        raise ValueError(f"Articulated model checksum mismatch for {name}")
    stats = Counter(raw=item["frames"], retained=report["retained_frames"], usable=report["usable_frames"],
                    segments=len(report["segments"]), observations=0, frames_over_20mm=0)
    for row in report["segments"]:
        segment = load_segment(folder/row["archive"], row, report)
        _, exact = clock.segment(segment["frame_index"])
        for field, values in exact.items():
            if not (segment[field] == values).all():
                raise ValueError(f"Incorrect source video time mapping for {name}")
        metrics = segment["metrics"]
        if (abs(metrics["arm_acceleration_rad_s2"]).max() > acceleration+2e-6 or
                row["control_arm_acceleration_peak_rad_s2"] > acceleration+2e-6 or
                metrics["finger_speed_ratio"].max() > 1.+2e-6):
            raise ValueError(f"Export exceeds actuator bounds for {name}")
        gate = row["training_gate"]
        stats["observations"] += gate["valid_tip_observations"]
        stats["frames_over_20mm"] += gate["frames_with_tip_over_20mm"]
        for mm, count in gate["tip_counts_within_mm"].items():
            stats["tips_le_" + mm + "mm"] += count
    receipt = dict(source=name, stats=dict(stats), report_sha256=file_hash(folder/"segments.json"),
                   config_sha256=report["config_sha256"], code_version=report["code_version"])
    path = receipt_path(out, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    save(path, **receipt)
    return receipt


def run(args):
    out, inputs = args.out.resolve(), args.inputs.resolve()
    index_file = inputs/"sources.json"
    index = json.loads(index_file.read_bytes())
    items = {x["source"]: x for x in index["episodes"]}
    if (len(items) != len(index["episodes"]) or sum(x["frames"] for x in items.values()) != index["frames"]
            or index["fps"] != 30 or not items):
        raise ValueError("Incomplete or inconsistent source inventory")
    out.mkdir(parents=True, exist_ok=True)
    lock = (out/".batch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = dict(inventory_sha256=file_hash(index_file), source_manifest_sha256=index["source_manifest_sha256"],
                  motion_profile=PROFILE, arm_acceleration_rad_s2=args.arm_acceleration_rad_s2,
                  episodes=len(items), source_frames=index["frames"], source_hours=index["hours"])
    plan = out/"batch.json"
    if plan.exists() and json.loads(plan.read_bytes()) != config:
        raise ValueError("Output directory already contains a different inventory or configuration")
    save(plan, **config)
    os.environ["RETARGET_WORKERS"] = str(args.workers)
    (out/"failures").mkdir(exist_ok=True)
    finished, failed, queued = set(), set(), set()
    pending = deque()
    stats = Counter()
    configs, versions = set(), set()

    def absorb(receipt):
        name = receipt["source"]
        if name not in items or name in finished or receipt["stats"]["raw"] != items[name]["frames"]:
            raise ValueError(f"Invalid receipt {name}")
        configs.add(receipt["config_sha256"])
        versions.add(receipt["code_version"])
        if len(configs) != 1 or len(versions) != 1:
            raise ValueError("Mixed solver configurations or revisions in the same corpus")
        stats.update(receipt["stats"])
        finished.add(name)

    for path in (out/"receipts").glob("*/*.json"):
        row = json.loads(path.read_bytes())
        if file_hash(out/"motion"/row["source"]/"segments.json") != row["report_sha256"]:
            raise ValueError(f"Episode report changed after verification: {row['source']}")
        absorb(row)
    for name in finished:
        (out/"failures"/(name+".json")).unlink(missing_ok=True)
    initial = len(finished)
    start = time.monotonic()
    active = {}
    attempts = Counter()
    ready = set()

    def progress(status):
        save(out/"progress.json", status=status, updated_utc=utc(), driver_pid=os.getpid(), workers=args.workers,
             total_episodes=len(items), processed_episodes=len(finished), failed_episodes=len(failed),
             ready_inputs=len(ready), in_flight=len(active), source_frames=index["frames"],
             raw_hours_processed=stats["raw"]/108000, retained_hours=stats["retained"]/108000,
             usable_hours=stats["usable"]/108000, elapsed_seconds=round(time.monotonic()-start),
             resumed_episodes=initial, **dict(stats))

    progress("retargeting")
    last_scan = last_write = 0.
    context = multiprocessing.get_context("forkserver")
    context.set_forkserver_preload(["tiangong_rehearsal.retarget.corpus_inputs",
                                    "tiangong_rehearsal.retarget.v01_dataset"])
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        while len(finished) + len(failed) < len(items):
            now = time.monotonic()
            if len(ready) < len(items) and now-last_scan >= 20:
                ready = {p.stem for p in (inputs/"inputs").glob("*/*.npz")} & items.keys()
                if (inputs/"inputs-complete.json").is_file() and len(ready) != len(items):
                    # The publisher can commit the marker while this directory scan is in progress.
                    ready = {p.stem for p in (inputs/"inputs").glob("*/*.npz")} & items.keys()
                    if len(ready) != len(items):
                        raise ValueError("Input staging marked complete with missing episodes")
                new = sorted(ready - finished - failed - queued)
                if not queued and not finished:
                    short = sorted(new, key=lambda s: items[s]["frames"])[:args.workers//4]
                    new = list(dict.fromkeys(short + new))
                queued.update(new)
                pending.extend(new)
                last_scan = now
            while pending and len(active) < 2*args.workers:
                name = pending.popleft()
                attempts[name] += 1
                future = pool.submit(process_episode, items[name], Path(index["release"]), inputs, out,
                                     args.arm_acceleration_rad_s2)
                active[future] = name
            if active:
                done, _ = wait(active, timeout=5, return_when=FIRST_COMPLETED)
                for future in done:
                    name = active.pop(future)
                    error_file = out/"failures"/(name+".json")
                    try:
                        result = future.result()
                    except Exception:
                        error = traceback.format_exc()
                        save(error_file, source=name, attempt=attempts[name], updated_utc=utc(), error=error)
                        print(f"{utc()} {name} attempt {attempts[name]}: {error.splitlines()[-1]}", flush=True)
                        if attempts[name] < 2:
                            pending.append(name)
                        else:
                            failed.add(name)
                        continue
                    absorb(result)
                    error_file.unlink(missing_ok=True)
            else:
                time.sleep(2)
            if time.monotonic()-last_write >= 15:
                progress("retargeting")
                last_write = time.monotonic()
    if failed or len(finished) != len(items) or stats["raw"] != index["frames"]:
        progress("incomplete")
        raise RuntimeError(f"{len(failed)} failed source episodes, see {out/'failures'}")
    progress("validating_training_manifest")
    dataset = build_v01_set((out/"motion"/name for name in sorted(items)), out/"training.json")
    splits = Counter()
    for segment in dataset["episodes"]:
        splits[segment["split"]] += segment["usable_frames"]
    if sum(splits.values()) > stats["usable"]:
        raise ValueError("Training manifest contains more usable frames than the retargeted corpus")
    save(out/"completion.json", completed_utc=utc(), **config, checked_episodes=len(finished),
         stats=dict(stats), training_usable_frames_by_split=dict(splits),
         training_sha256=file_hash(out/"training.json"), code_version=next(iter(versions)),
         config_sha256=next(iter(configs)))
    progress("complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="Directory with sources.json and prepared inputs/")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--arm-acceleration-rad-s2", type=float, required=True)
    arguments = parser.parse_args()
    if arguments.workers < 1 or not 0 < arguments.arm_acceleration_rad_s2 < float("inf"):
        parser.error("workers and the acceleration limit must be positive")
    run(arguments)

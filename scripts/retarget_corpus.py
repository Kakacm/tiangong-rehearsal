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

from retarget_handover import Handover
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
    state = out
    if args.node is not None:
        if Path(args.node).name != args.node:
            raise ValueError("Invalid node name")
        partition = json.loads(args.assignment.read_bytes())
        if partition["inventory_sha256"] != file_hash(index_file):
            raise ValueError("Worker assignment refers to a different inventory")
        names = partition["nodes"][args.node]["sources"]
        if len(names) != len(set(names)) or not set(names) <= items.keys():
            raise ValueError("Invalid source assignment")
        items = {name: items[name] for name in names}
        state = out/"control"/args.node
        state.mkdir(parents=True, exist_ok=True)
    target_frames = sum(item["frames"] for item in items.values())
    schedule = None
    lock_name = ".expanded-pool.lock" if args.replace_driver else ".batch.lock"
    if getattr(args,"schedule",None):
        document = json.loads(args.schedule.read_bytes())
        if document["assignment_sha256"] != file_hash(args.assignment):
            raise ValueError("Dispatch schedule refers to a different ownership assignment")
        schedule = document["nodes"][args.node]
        order = schedule["order"]
        bridge = set(schedule["safe_during_handover"])
        if len(order) != len(items) or set(order) != items.keys() or not bridge <= items.keys():
            raise ValueError("Dispatch schedule has missing or foreign sources")
        lock_name = ".scheduled-" + file_hash(args.schedule)[:16] + ".lock"
    lock = (state/lock_name).open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = dict(inventory_sha256=file_hash(index_file), source_manifest_sha256=index["source_manifest_sha256"],
                  motion_profile=PROFILE, arm_acceleration_rad_s2=args.arm_acceleration_rad_s2,
                  episodes=len(items), source_frames=target_frames, source_hours=target_frames/108000)
    plan = state/"batch.json"
    if plan.exists():
        previous = json.loads(plan.read_bytes())
        if previous != config:
            totals = {"episodes", "source_frames", "source_hours"}
            if (not schedule or not args.replace_driver or previous != schedule["previous_batch"]
                    or any(previous.get(k) != config[k] for k in config.keys() - totals)):
                raise ValueError("Output directory already contains a different inventory or configuration")
            save(state/("batch-before-" + file_hash(args.schedule)[:16] + ".json"), **previous)
    save(plan, **config)
    os.environ["RETARGET_WORKERS"] = str(args.workers)
    (state/"failures").mkdir(exist_ok=True)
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

    def existing(name):
        if name in finished:
            return True
        path = receipt_path(out, name)
        if not path.is_file():
            return False
        row = json.loads(path.read_bytes())
        if file_hash(out/"motion"/row["source"]/"segments.json") != row["report_sha256"]:
            raise ValueError(f"Episode report changed after verification: {row['source']}")
        absorb(row)
        return True

    for name in items:
        existing(name)
    for name in finished:
        (state/"failures"/(name+".json")).unlink(missing_ok=True)
    initial = len(finished)
    start = time.monotonic()
    active = {}
    attempts = Counter()
    ready = set()
    handover = Handover(args.replace_driver, state, out) if args.replace_driver else None
    # The old dispatcher consumes IDs in ascending order. During the handover start
    # at the opposite end, outside its already submitted prefix, and leave open sources alone.
    cutoff = sorted(items)[len(items)//2] if handover else None

    def progress(status):
        save(state/"progress.json", status=status, updated_utc=utc(), driver_pid=os.getpid(), workers=args.workers,
             total_episodes=len(items), processed_episodes=len(finished), failed_episodes=len(failed),
             ready_inputs=len(ready), in_flight=len(active), previous_workers=handover.resident if handover else 0, source_frames=target_frames,
             raw_hours_processed=stats["raw"]/108000, retained_hours=stats["retained"]/108000,
             usable_hours=stats["usable"]/108000, elapsed_seconds=round(time.monotonic()-start),
             resumed_episodes=initial, **dict(stats))

    progress("retargeting")
    last_scan = last_write = 0.
    context = multiprocessing.get_context("forkserver")
    context.set_forkserver_preload(["tiangong_rehearsal.retarget.corpus_inputs",
                                    "tiangong_rehearsal.retarget.v01_dataset"])
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        while len(finished) + len(failed) < len(items) or handover is not None:
            now = time.monotonic()
            old_slots = handover.slots_in_use() if handover else 0
            draining = handover is not None and not handover.done
            if handover and handover.done:
                for name in items:
                    if name not in active.values():
                        existing(name)
                if schedule:
                    # Rebuild the queue in its full priority order once the previous pool has drained.
                    pending.clear()
                    queued = set(active.values())
                handover = None
                last_scan = 0.
            if (len(ready) < len(items) or len(queued|finished) < len(items)) and now-last_scan >= 20:
                ready = {p.stem for p in (inputs/"inputs").glob("*/*.npz")} & items.keys()
                if (inputs/"inputs-complete.json").is_file() and len(ready) != len(items):
                    # The publisher can commit the marker while this directory scan is in progress.
                    ready = {p.stem for p in (inputs/"inputs").glob("*/*.npz")} & items.keys()
                    if len(ready) != len(items):
                        raise ValueError("Input staging marked complete with missing episodes")
                available = ready - finished - failed - queued
                if schedule:
                    if draining:
                        available &= bridge
                    new = [s for s in order if s in available]
                else:
                    new = sorted(available)
                    if draining:
                        new = [s for s in reversed(new) if s > cutoff]
                if draining:
                    new = [s for s in new if not (out/"motion"/s).exists()]
                if not schedule and not queued and not finished and not draining:
                    short = sorted(new, key=lambda s: items[s]["frames"])[:args.workers//4]
                    new = list(dict.fromkeys(short + new))
                queued.update(new)
                pending.extend(new)
                last_scan = now
            inflight_limit = max(0,args.workers-old_slots) if draining else 2*args.workers
            while pending and len(active) < inflight_limit:
                name = pending.popleft()
                if existing(name):
                    continue
                attempts[name] += 1
                future = pool.submit(process_episode, items[name], Path(index["release"]), inputs, out,
                                     args.arm_acceleration_rad_s2)
                active[future] = name
            if active:
                done, _ = wait(active, timeout=5, return_when=FIRST_COMPLETED)
                for future in done:
                    name = active.pop(future)
                    error_file = state/"failures"/(name+".json")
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
    if failed or len(finished) != len(items) or stats["raw"] != target_frames:
        progress("incomplete")
        raise RuntimeError(f"{len(failed)} failed source episodes, see {state/'failures'}")
    if args.node is not None:
        save(state/"worker-complete.json", completed_utc=utc(), **config, node=args.node,
             checked_episodes=len(finished), stats=dict(stats), config_sha256=next(iter(configs)),
             code_version=next(iter(versions)))
        progress("complete")
        return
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
    parser.add_argument("--replace-driver", type=int, help="Drain this node's running pool and expand it without interrupting active solves")
    parser.add_argument("--node", help="Process only this node's disjoint assignment")
    parser.add_argument("--assignment", type=Path, help="Complete source-to-node partition")
    parser.add_argument("--schedule",type=Path,help="Verified handover sources and dispatch order for this partition")
    parser.add_argument("--arm-acceleration-rad-s2", type=float, required=True)
    arguments = parser.parse_args()
    if (arguments.node is None) != (arguments.assignment is None):
        parser.error("--node and --assignment must be supplied together")
    if arguments.replace_driver and not arguments.node:
        parser.error("--replace-driver requires a node assignment")
    if arguments.schedule and not arguments.node:
        parser.error("--schedule requires a node assignment")
    if arguments.workers < 1 or not 0 < arguments.arm_acceleration_rad_s2 < float("inf"):
        parser.error("workers and the acceleration limit must be positive")
    run(arguments)

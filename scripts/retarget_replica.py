"""Publish, verify and assemble completed episode bundles on a corpus filesystem."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from collections import Counter
from datetime import datetime, timezone
import fcntl
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relative(name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Invalid bundle path {name!r}")
    return path


def receipt_name(name):
    if not name.startswith("episode_") or Path(name).name != name:
        raise ValueError(f"Invalid episode ID {name!r}")
    return Path("receipts")/name[-2:]/(name+".json")


def record(root, name):
    receipt = receipt_name(name)
    proof = json.loads((root/receipt).read_bytes())
    folder = Path("motion")/name
    report_path = folder/"segments.json"
    if proof["source"] != name or sha(root/report_path) != proof["report_sha256"]:
        raise ValueError(f"Invalid receipt for {name}")
    report = json.loads((root/report_path).read_bytes())
    if report["source"]["episode_id"] != name:
        raise ValueError(f"Different source in {report_path}")
    files = {str(report_path):proof["report_sha256"]}
    if report["segments"]:
        files[str(folder/relative(report["model"]))] = report["model_sha256"]
    for row in report["segments"]:
        files[str(folder/relative(row["archive"]))] = row["archive_sha256"]
    files[str(receipt)] = sha(root/receipt)
    return dict(source=name, files=files)


def map_records(function, records):
    records = list(records)
    if len(records)<2:
        return list(map(function,records))
    with ThreadPoolExecutor(max_workers=min(4,len(records))) as pool:
        return list(pool.map(function,records))


def verify_record(root, row):
    for name,digest in row["files"].items():
        if sha(root/relative(name)) != digest:
            raise ValueError(f"Replica checksum mismatch: {root/name}")
    return len(row["files"])


def verify(root, records):
    return sum(map_records(partial(verify_record,root),records))


def verify_manifest(root):
    lines = (root/"checksums.sha256").read_bytes().splitlines(keepends=True)
    if not lines:
        raise ValueError("Empty corpus checksum manifest")
    workers = min(4,len(lines))

    def check(start):
        block = b"".join(lines[start::workers])
        result = subprocess.run(["sha256sum","--check","--strict","--quiet","-"],cwd=root,
                                input=block,capture_output=True)
        if result.returncode:
            detail = (result.stdout+result.stderr).decode(errors="replace")[-1000:]
            raise ValueError(f"Corpus checksum verification failed: {detail}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(check,range(workers)))
    return len(lines)


def copy_record(root, destination, row):
    # Allocate a fresh inode for each copied file, even when both directories share GPFS.
    for name,digest in row["files"].items():
        rel = relative(name)
        target = destination/rel
        source = root/rel
        if target.is_file() and sha(target) == digest:
            if os.path.samefile(source,target):
                raise ValueError(f"Replica is hard-linked to its source: {target}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as stream:
            temp = Path(stream.name)
        try:
            shutil.copy2(source,temp)
            if sha(temp) != digest:
                raise ValueError(f"Checksum mismatch during replica transfer: {target}")
            os.replace(temp,target)
        finally:
            temp.unlink(missing_ok=True)


def copy(root, destination, records):
    records = list(records)
    paths = [relative(name) for row in records for name in row["files"]]
    write = partial(copy_record,root,destination)
    # Each episode keeps its publication order, including its receipt last.
    if len(set(paths))==len(paths):
        map_records(write,records)
    else:
        for row in records:
            write(row)


def check_catalog_part(task):
    from tiangong_rehearsal.retarget.v01_dataset import build_v01_set
    root,part,names=task
    build_v01_set([root/"motion"/name for name in names],part,holdout_fraction=0.)
    return part


def build_parallel_catalog(root, names, workers=32, chunk_size=128):
    from tiangong_rehearsal.retarget.pipeline import save
    from tiangong_rehearsal.retarget.v01 import FORMAT
    from tiangong_rehearsal.retarget.v01_dataset import group_splits

    names=sorted(names)
    sources=[json.loads((root/"motion"/name/"segments.json").read_bytes())["source"] for name in names]
    splits=group_splits(sources,.1)
    result=dict(format=FORMAT,version=1,holdout_fraction=.1,split_by=["collector_id","scene_id"],
                source_splits=splits,episodes=[],rejected=[])
    with tempfile.TemporaryDirectory(dir=root,prefix=".catalog-parts-") as tmp:
        folder=Path(tmp)
        jobs=[(root,folder/f"{i}.json",names[i:i+chunk_size]) for i in range(0,len(names),chunk_size)]
        with ProcessPoolExecutor(max_workers=min(workers,len(jobs))) as pool:
            for part in pool.map(check_catalog_part,jobs):
                batch=json.loads(part.read_bytes())
                for field in ("episodes","rejected"):
                    for row in batch[field]:
                        if "split" in row:
                            # Missing source IDs/scene IDs are unassigned in both the local and global split.
                            assigned=splits[row["source_id"]]
                            if (row["split"]=="unassigned")!=(assigned=="unassigned"):
                                raise ValueError("Source group eligibility changed during assembly")
                            row["split"]=assigned
                            row["report"]=os.path.relpath(folder/row["report"],root)
                        result[field].append(row)
    save(root/"training.json",**result)
    return result


def finalize(root):
    from tiangong_rehearsal.retarget.pipeline import save

    lock = (root/".full-catalog.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX)
    if (root/"completion.json").is_file():
        return
    batch = json.loads((root/"batch.json").read_bytes())
    assignment = json.loads((root/"assignment.json").read_bytes())
    census = json.loads((root/"selection-by-source.json").read_bytes())
    if assignment["inventory_sha256"] != sha(root/"sources.json") or batch["inventory_sha256"] != assignment["inventory_sha256"]:
        raise ValueError("Different source inventory used for production")
    expected = {k:node for node,data in assignment["nodes"].items() for k in data["sources"]}
    if expected.keys() != census.keys() or len(expected)!=sum(len(v["sources"]) for v in assignment["nodes"].values()):
        raise ValueError("Incomplete or overlapping source assignments")
    stats = Counter()
    versions, configs = set(), set()
    for name in sorted(expected):
        receipt = json.loads((root/receipt_name(name)).read_bytes())
        if receipt["source"] != name or [receipt["stats"]["retained"],receipt["stats"]["segments"]] != census[name]:
            raise ValueError(f"Coverage mismatch for {name}")
        if sha(root/"motion"/name/"segments.json")!=receipt["report_sha256"]:
            raise ValueError(f"Unverified episode report for {name}")
        versions.add(receipt["code_version"])
        configs.add(receipt["config_sha256"])
        stats.update(receipt["stats"])
    if len(versions)!=1 or len(configs)!=1 or stats["raw"]!=batch["source_frames"]:
        raise ValueError("Different solver revisions or incomplete raw frames")
    dataset = build_parallel_catalog(root,expected)
    splits = Counter()
    for entry in dataset["episodes"]:
        splits[entry["split"]]+=entry["usable_frames"]
    save(root/"completion.json",completed_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
         **batch,checked_episodes=len(expected),stats=dict(stats),training_usable_frames_by_split=dict(splits),
         training_sha256=sha(root/"training.json"),code_version=versions.pop(),config_sha256=configs.pop())


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["list","records","verify","verify-manifest","copy","finalize"])
    parser.add_argument("root",type=Path)
    parser.add_argument("destination",nargs="?",type=Path)
    args=parser.parse_args()
    if args.mode=="list":
        for path in (args.root/"receipts").glob("*/*.json"):
            print(path.stem)
    elif args.mode=="records":
        names = (line.strip() for line in sys.stdin if line.strip())
        print(json.dumps(map_records(partial(record,args.root),names),separators=(",",":")))
    elif args.mode=="verify":
        print(verify(args.root,json.load(sys.stdin)))
    elif args.mode=="verify-manifest":
        print(verify_manifest(args.root))
    elif args.mode=="copy":
        if args.destination is None:
            parser.error("copy requires a destination")
        copy(args.root,args.destination,json.load(sys.stdin))
    else:
        finalize(args.root)

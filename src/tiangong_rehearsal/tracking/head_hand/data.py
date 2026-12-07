"""Cache contiguous head/hand references; construct windows without crossing span boundaries."""
import argparse
import hashlib
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
from pathlib import Path

import numpy as np
import torch

from ..asset import ASSET, DATA, RUNS, sha
from ..config.presets import run_preset
from ..reference import OFFSETS, OUT, atomic_json, read_source, read_span
from ..tasks.reference_bank import select_reference_spans

ROOT = RUNS / "head_hand"


def cache_split(selection, digest, split, directory, workers):
    manifest = [dict(archive=r["archive"], sha256=r["sha256"], source=r["source"], **s) for r, s in selection]
    signature = hashlib.sha256(json.dumps([3, digest, split, manifest], sort_keys=True).encode()).hexdigest()
    dest = directory / signature
    if (dest / "manifest.json").is_file():
        return dest
    directory.mkdir(parents=True, exist_ok=True)
    drives = json.loads((ASSET / "asset.json").read_bytes())["drives"]
    starts = np.cumsum([0, *[s["samples"] for _, s in selection]], dtype=np.int64)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        path = Path(tmp)/"cache"
        path.mkdir()
        raw = np.lib.format.open_memmap(path/"frames.npy", mode="w+", dtype="float32", shape=(int(starts[-1]), 30))
        def write(group):
            record = selection[group[0]][0]
            archive = DATA/record["archive"]
            if sha(archive) != record["sha256"]:
                raise ValueError(f"Reference checksum mismatch: {archive}")
            source = read_source(archive)
            counts = np.zeros(3, dtype=np.int64)
            for i in group:
                row, span = selection[i]
                a = read_span(row, span, drives, source=source, full_hands=True)
                q, v, vis = a["q"][:, 29:], a["qd"][:, 29:], a["human"][:, -2:].astype(bool)
                raw[starts[i]:starts[i+1]] = np.column_stack((q, v, vis))
                hidden = ~vis[:-1] & ~vis[1:]
                hands = q[:, 2:].reshape(-1, 2, 6)
                counts += (hidden.sum(), ((np.abs(np.diff(hands, axis=0)).max(-1) < 1e-7) & hidden).sum(),
                           ((np.abs(hands[1:]).max(-1) < 1e-7) & hidden).sum())
            return counts
        groups = [list(g) for _, g in groupby(range(len(selection)), lambda i: selection[i][0]["archive"])]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            counts = sum(pool.map(write, groups))
        raw.flush()
        atomic_json(path/"manifest.json", dict(index_sha256=digest, selection_sha256=signature,
                    split=split, spans=manifest, hidden_transitions=int(counts[0]),
                    hidden_unchanged=int(counts[1]), hidden_zero=int(counts[2])))
        try:
            os.rename(path, dest)
        except OSError:
            if not (dest/"manifest.json").is_file():
                raise
    return dest


def prepare(directory=ROOT/"cache", workers=6, per_vendor=None, exclude_setup=None):
    cfg = run_preset("body_v4")
    cfg.data.all_train = per_vendor is None
    cfg.data.train_per_vendor = per_vendor
    cfg.eval.long_eval_steps = 0
    digest = sha(OUT/"index.json")
    index = json.loads((OUT/"index.json").read_bytes())
    if exclude_setup:
        previous = json.loads(Path(exclude_setup).read_bytes())
        if previous["index_sha256"] != digest:
            raise ValueError("Excluded evaluation panel uses another reference index")
        reserved = {r["source"] for r in previous["heldout"] + previous["long_heldout"] if r["split"] == "train"}
        index["records"] = [r for r in index["records"] if r["source"] not in reserved]
    train, held, _ = select_reference_spans(index, cfg.span_selection, digest)
    if {r["source"] for r,_ in train} & {r["source"] for r,_ in held}:
        raise ValueError("Training and evaluation share sources")
    return {name: cache_split(spans, digest, name, Path(directory), workers)
            for name, spans in (("eval", held), ("train", train))}


class Windows:
    def __init__(self, directory, device):
        self.manifest = json.loads((directory/"manifest.json").read_bytes())
        data = np.load(directory/"frames.npy", mmap_mode="c")
        self.raw = torch.as_tensor(data, device=device)
        spans = self.manifest["spans"]
        starts = np.cumsum([0] + [r["samples"] for r in spans[:-1]])
        anchors = np.concatenate([np.arange(start, start+r["windows"]-1) for start, r in zip(starts, spans)])
        self.anchors = torch.as_tensor(anchors, device=device)
        self.offset = torch.as_tensor(OFFSETS, device=device)

    def __len__(self):
        return len(self.anchors)

    def __getitem__(self, idx):
        f = self.anchors[idx]
        window = self.raw[f[..., None]+self.offset]
        after = self.raw[f+1]
        return window[..., :14], window[..., 14:28], window[..., 28:].bool(), after[..., :14], after[..., 28:].bool()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=ROOT/"cache")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--train-per-vendor", type=int)
    p.add_argument("--exclude-setup", type=Path)
    a = p.parse_args()
    print(prepare(a.cache, a.workers, a.train_per_vendor, a.exclude_setup), flush=True)

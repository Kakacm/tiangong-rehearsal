"""Contiguous 50 Hz reference spans, FK targets and return-weighted reset sampling."""

from collections import defaultdict

from pathlib import Path

import numpy as np
import torch

from ..asset import DATA, sha
from ..reference import OFFSETS, read_source, read_span
from .kinematics import support_geometry, wrist_points
from ..config.load import legacy_task_cfg
from ..config.task import DEFAULT_ACTION, ActionCfg
from ..mdp.manager import RewardManager
from .state import DT


def pick_records(index, split_name, per_vendor, seed, min_steps):
    source = defaultdict(list)
    for record in index["records"]:
        if record["split"] == split_name:
            for span in record["spans"]:
                if span["windows"] >= min_steps:
                    source[record["vendor"]].append((record, span))
    selected = []
    rng = np.random.default_rng(seed)
    for vendor, items in sorted(source.items()):
        if per_vendor is None:
            selected.extend(items)
            continue
        seen = set()
        for i in rng.permutation(len(items)):
            record, span = items[i]
            if record["source"] in seen:
                continue
            selected.append((record, span))
            seen.add(record["source"])
            if len(seen) == per_vendor:
                break
        if len(seen) < per_vendor:
            raise ValueError(f"Not enough independent {split_name} episodes for {vendor}")
    return selected


class ReferenceMotionBank:
    """A flat device tensor per field, with explicit valid start/end frames for every span."""

    paired_fields: frozenset[str] = frozenset()

    def __init__(self, selection, fk, device, action_mode=DEFAULT_ACTION, reward_max=None, tokenizer=None, paired_window_dir=None):
        self.device = device
        self.tokenizer = tokenizer
        self.passthrough = ActionCfg(action_mode).mode == "passthrough"
        if reward_max is None:
            reward_max = RewardManager(legacy_task_cfg({"action_mode": action_mode})).reward_max
        self.reward_max = reward_max

        def on_device(values):
            return torch.as_tensor(values, device=device)

        groups = defaultdict(list)
        start, length, samples = [], [], []
        self.manifest = []
        pos = 0
        verified = set()
        last_archive = None
        for record, span in selection:
            if record["archive"] not in verified:
                if sha(DATA / record["archive"]) != record["sha256"]:
                    raise ValueError("Reference checksum mismatch")
                verified.add(record["archive"])
            if record["archive"] != last_archive:
                source = read_source(DATA / record["archive"])
                last_archive = record["archive"]
            arr = read_span(record, span, fk.drives, source=source, full_hands=self.passthrough)
            if paired_window_dir is not None:
                # Paired sensor features live on the same verified 50 Hz span as the reference.
                file = Path(paired_window_dir) / f"{record['sha256']}-{span['first_ns']}.npz"
                with np.load(file, allow_pickle=False) as pair:
                    expected = span["first_ns"] + np.arange(span["samples"], dtype=np.int64)*20_000_000
                    clock = pair["timestamp_ns"]
                    if clock.dtype != np.int64 or not np.array_equal(clock, expected):
                        raise ValueError(f"Paired sensor clock differs in {file}")
                    names = set(pair.files) - {"timestamp_ns"}
                    if not names or names & arr.keys() or (self.paired_fields and names != self.paired_fields):
                        raise ValueError(f"Incompatible paired sensor channels in {file}")
                    self.paired_fields = frozenset(names)
                    for key in names:
                        values = pair[key]
                        if values.ndim != 3 or len(values) != len(clock) or values.dtype != np.float32 or not np.isfinite(values).all():
                            raise ValueError(f"Invalid {key} in {file}")
                        arr[key] = values
            for k, x in arr.items():
                groups[k].append(x)
            start.append(pos)
            length.append(span["windows"])
            samples.append(span["samples"])
            pos += span["samples"]
            self.manifest.append(
                dict(
                    archive=record["archive"],
                    sha256=record["sha256"],
                    split=record["split"],
                    source=record["source"],
                    vendor=record["vendor"],
                    **span,
                )
            )
        self.arr = {k: on_device(np.concatenate(v, axis=0)) for k, v in groups.items()}
        del groups
        self.offset = on_device(OFFSETS)
        self.starts = on_device(start)
        self.ends = self.starts + on_device(length) - 1
        self.end_for_frame = torch.repeat_interleave(self.ends, on_device(samples).long())
        # One-second return bins sample only starts with a valid outgoing transition.
        bins = [
            (j, t, min(t + 50, s + num - 1))
            for j, (s, num) in enumerate(zip(start, length))
            for t in range(s, s + num - 1, 50)
        ]
        self.bin_clip, self.bin_start, self.bin_stop = on_device(bins).T.long()
        self.bin_return = torch.zeros(len(bins), device=device)
        self.bin_avg = torch.full((len(bins),), 1 / len(bins), device=device)
        # Write directly into the final tensors. Lists of FK views would retain full
        # body transforms and concatenation would temporarily duplicate the corpus.
        block = 4096
        with torch.no_grad():
            for i in range(0, pos, block):
                a = slice(i, i + block)
                p, R = fk.forward(self.arr["root_p"][a], self.arr["root_R"][a], self.arr["q"][a])
                c, cr, tips = fk.observations(p, R)
                geom = {
                    "bp": p[:, fk.body_indices],
                    "br": R[:, fk.body_indices],
                    "c": c,
                    "cr": cr,
                    "tips": tips,
                }
                geom["wrist"] = wrist_points(c, cr, tips, p[:, fk.wrists], R[:, fk.wrists])
                sole = fk.soles(geom["bp"], geom["br"])
                geom["support"] = support_geometry(fk.center_of_mass(p, R), sole)
                for key, value in geom.items():
                    if i == 0:
                        self.arr[key] = value.new_empty((pos, *value.shape[1:]))
                    self.arr[key][a].copy_(value)

    def window(self, f, supervision=False):
        at = f.unsqueeze(-1) + self.offset
        ref = {
            "q": self.arr["q"][at],
            "qd": self.arr["qd"][at],
            "root_R": self.arr["root_R"][at],
            "human": self.arr["human"][f],
        }
        for key in getattr(self, "paired_fields", ()):
            ref[key] = self.arr[key][f]
        if self.tokenizer is not None:
            with torch.no_grad():
                ref["head_hand_tokens"], ref["head_hand_commands"] = self.tokenizer(ref["q"][..., 29:], ref["qd"][..., 29:])
        if self.passthrough and supervision:
            ref.update(
                next_hand=self.arr["q"][f + 1, 31:],
                next_visible=self.arr["human"][f + 1, -2:].bool(),
                window_visible=self.arr["human"][at, -2:].bool(),
            )
        return ref

    def sample(self, n, generator):
        soft = (-25 * self.bin_return / ((self.reward_max * DT) / (1 - 0.99))).softmax(0)
        self.bin_avg.lerp_(soft, 0.001)
        prob = 0.5 / len(soft) + 0.4 * soft + 0.1 * self.bin_avg / self.bin_avg.sum()
        b = torch.multinomial(prob, n, replacement=True, generator=generator)
        f = (
            self.bin_start[b]
            + (
                torch.rand(n, device=self.device, generator=generator)
                * (self.bin_stop[b] - self.bin_start[b])
            ).long()
        )
        return f, self.bin_clip[b], b

    def feedback(self, b, ret):
        if b.numel() == 0:
            return
        denom = torch.zeros_like(self.bin_return).scatter_add_(0, b, torch.ones_like(ret))
        total = torch.zeros_like(self.bin_return).scatter_add_(0, b, ret)
        ids = denom > 0
        self.bin_return[ids] = 0.9 * self.bin_return[ids] + 0.1 * total[ids] / denom[ids]


def panel_spans(panel, index, index_digest, horizon):
    """Verify the whole span against the indexed eval split before admitting it to a timed run."""
    if panel["index_sha256"] != index_digest or panel["horizon"] != horizon:
        raise ValueError("Evaluation panel index or horizon differs")
    records = {r["archive"]: r for r in index["records"] if r["split"] == "eval"}
    selected = []
    sources = set()
    for row in panel["heldout"]:
        record = records.get(row["archive"])
        span = {key: row[key] for key in ("start", "stop", "first_ns", "samples", "windows")}
        if (
            record is None
            or any(row[key] != record[key] for key in ("sha256", "source", "vendor", "split"))
            or span not in record["spans"]
            or span["windows"] <= horizon
            or row["source"] in sources
        ):
            raise ValueError(f"Invalid or repeated eval episode: {row['source']}")
        sources.add(row["source"])
        selected.append((record, span))
    vendors = {r["vendor"] for r in records.values()}
    if (
        not vendors
        or panel["per_vendor"] < 1
        or any(sum(r["vendor"] == vendor for r, _ in selected) != panel["per_vendor"] for vendor in vendors)
    ):
        raise ValueError("Evaluation panel must represent each vendor equally")
    return selected


def select_reference_spans(index, config, index_digest):
    """Choose source-disjoint train/evaluation spans, before partitioning training across ranks."""
    from json import loads

    train_index = index
    evaluation_index = index
    if config.codec_splits:
        manifest = loads(config.codec_splits.read_bytes())
        if manifest["index_sha256"] != index_digest:
            raise ValueError("Development index differs")
        groups = dict(zip(manifest["sources"], manifest["groups"]))
        train_index = {
            "records": [record for record in index["records"] if groups.get(record["source"]) == 0]
        }
        if config.development:
            evaluation_index = {
                "records": [
                    record for record in index["records"] if groups.get(record["source"]) == config.dev_group
                ]
            }
    split, seed = ("train", config.data_seed + 137) if config.development else ("eval", config.data_seed + 1)
    if config.eval_panel:
        if config.development:
            raise ValueError(
                "An evaluation panel uses held-out episodes; development uses reserved training episodes"
            )
        held = panel_spans(loads(config.eval_panel.read_bytes()), index, index_digest, config.eval_steps)
    else:
        held = pick_records(evaluation_index, split, config.eval_per_vendor, seed, config.eval_steps + 1)
    long_held = []
    if config.long_eval_steps:
        taken = {record["source"] for record, _ in held}
        long_index = {"records": [r for r in evaluation_index["records"] if r["source"] not in taken]}
        long_held = pick_records(
            long_index, split, config.long_eval_per_vendor, seed + 1, config.long_eval_steps + 1
        )
    if config.development and not config.codec_splits:
        reserved = {record["source"] for record, _ in held + long_held}
        train_index = {"records": [record for record in index["records"] if record["source"] not in reserved]}
    training = pick_records(
        train_index,
        "train",
        None if config.all_train else config.train_per_vendor,
        config.data_seed,
        2 if config.all_train else 34,
    )
    return training, held, long_held

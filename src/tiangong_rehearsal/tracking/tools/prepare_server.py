"""List the reproducible environment, 43-axis asset and motion-only inputs for a development run.

Four lists are written, each relative to the root it should be synced from: ``repo.txt`` (this checkout),
``assets.txt`` (``TIANGONG_ASSETS``), ``data.txt`` (``TIANGONG_DATA``) and ``external.txt`` (the IsaacLab/Newton
sources behind ``external/``).
"""

import argparse
import json
from pathlib import Path

from ... import paths
from ..asset import ASSET, DATA, sha
from ..reference import OUT, atomic_json
from ..sources import package_sources
from ..tasks.reference_bank import panel_spans, pick_records

EXTERNAL = paths.REPO / "external"
SKIP = {".git", "__pycache__", ".pytest_cache"}


def tree(base):
    return {p for p in base.rglob("*") if p.is_file() and not SKIP.intersection(p.parts)}


def relative(files, root):
    root = root.resolve()
    try:
        return sorted(str(p.resolve().relative_to(root)) for p in files)
    except ValueError as error:
        raise ValueError(f"Transfer inputs must live under {root}") from error


def prepare(plan, data_seed, eval_steps, eval_per_vendor, eval_panel=None, codec_confirmation=None):
    index = json.loads((OUT / "index.json").read_bytes())
    training = pick_records(index, "train", None, data_seed, 2)
    held = (
        panel_spans(json.loads(eval_panel.read_bytes()), index, sha(OUT / "index.json"), eval_steps)
        if eval_panel
        else pick_records(index, "eval", eval_per_vendor, data_seed + 1, eval_steps + 1)
    )
    refs = {DATA / r["archive"]: r["sha256"] for r, _ in training + held}
    repo = {paths.REPO / "pyproject.toml", paths.REPO / "uv.lock", *(paths.REPO / "scripts").glob("*.sh")}
    repo.update(package_sources())
    repo.update(tree(paths.CONFIGS))
    assets = tree(paths.ASSETS)
    data = {OUT / "index.json", *refs} | tree(ASSET)
    if eval_panel:
        data.add(eval_panel)
    if codec_confirmation:
        receipt = json.loads(codec_confirmation.read_bytes())
        weights = Path(receipt["selected"]) / "weights.pt"
        splits = paths.DATA / "tracking/hand_passthrough/reference_cache/manifest.json"
        if sha(weights) != receipt["weights_sha256"] or sha(splits) != receipt["cache_sha256"]:
            raise ValueError("Codec transfer files differ from confirmation")
        data.update((codec_confirmation, weights, splits))
    external = {EXTERNAL / "newton-source.json"} | tree(EXTERNAL / "IsaacLab") | tree(EXTERNAL / "newton")
    plan.mkdir(parents=True, exist_ok=True)
    lists = dict(repo=relative(repo, paths.REPO), assets=relative(assets, paths.ASSETS), data=relative(data, paths.DATA),
                 external=relative(external, EXTERNAL))
    for name, names in lists.items():
        (plan / f"{name}.txt").write_text("\n".join(names) + "\n")
    (plan / "motion.sha256").write_text(
        "".join(f"{v}  {k.resolve().relative_to(paths.DATA.resolve())}\n" for k, v in sorted(refs.items()))
    )
    files = repo | assets | data | external
    atomic_json(
        plan / "inputs.json",
        dict(
            train_source_episodes=len({r["source"] for r, _ in training}),
            train_spans=len(training),
            train_windows=sum(s["windows"] for _, s in training),
            eval_sources=[r["source"] for r, _ in held],
            eval_panel_sha256=sha(eval_panel) if eval_panel else None,
            data_seed=data_seed,
            eval_steps=eval_steps,
            motion_archives=len(refs),
            motion_bytes=sum(p.stat().st_size for p in refs),
            total_bytes=sum(p.stat().st_size for p in files),
            total_files=sum(map(len, lists.values())),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--data-seed", type=int, default=1627)
    cli.add_argument("--eval-steps", type=int, default=125)
    cli.add_argument("--eval-per-vendor", type=int, default=2)
    cli.add_argument("--eval-panel", type=Path)
    cli.add_argument("--codec-confirmation", type=Path)
    args = cli.parse_args()
    prepare(
        args.out,
        args.data_seed,
        args.eval_steps,
        args.eval_per_vendor,
        args.eval_panel,
        args.codec_confirmation,
    )

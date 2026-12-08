"""One atomic directory per optimizer step. Rank-local clocks/RNG are captured after the last microbatch."""

from dataclasses import asdict
import os
from pathlib import Path
import random
import shutil
import tempfile

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import (
    get_state_dict,
    get_model_state_dict,
    set_state_dict,
    set_model_state_dict,
    StateDictOptions,
)

from ..configs.schema import upgrade_visual_config
from ..contracts.deploy_contract import DeployContract
from .distributed import bare


def rng_state(device):
    name, keys, pos, gauss, cached = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=(name, keys.tolist(), pos, gauss, cached),
        cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    )


def set_rng(state, device):
    random.setstate(state["python"])
    name, keys, *rest = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), *rest))
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def save_checkpoint(root, trainer):
    rt = trainer.rt
    # DCP gathers sharded model and optimizer tensors using canonical, unwrapped parameter names.
    options = StateDictOptions(full_state_dict=True, cpu_offload=True)
    model, optim = get_state_dict(bare(trainer.model), trainer.optimizer, options=options)
    ema = get_model_state_dict(bare(trainer.ema), options=options)
    local = dict(rng=rng_state(rt.device), cursor=trainer.cursor.state_dict())
    ranks = [None] * rt.world if rt.rank == 0 else None
    if rt.world > 1:
        dist.gather_object(local, ranks, dst=0)
    else:
        ranks = [local]
    root = Path(root)
    destination = root / f"step-{trainer.step:08d}"
    status = [None]
    if rt.rank == 0:
        root.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=".checkpoint-", dir=root))
        try:
            if trainer.contract is not None:
                trainer.contract.write(tmp)
            payload = dict(
                schema_version=1,
                step=trainer.step,
                config=asdict(trainer.cfg),
                contract=asdict(trainer.contract) if trainer.contract is not None else None,
                model=model,
                ema=ema,
                optimizer=optim,
                scheduler=trainer.scheduler.state_dict(),
                ranks=ranks,
            )
            with (tmp / "state.pt.tmp").open("wb") as stream:
                torch.save(payload, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp / "state.pt.tmp", tmp / "state.pt")
            os.rename(tmp, destination)
        except Exception as exc:
            status[0] = f"Atomic checkpoint publication failed: {exc}"
            if rt.world == 1:
                raise
        finally:
            if tmp.exists():
                shutil.rmtree(tmp)
    if rt.world > 1:
        dist.broadcast_object_list(status, src=0)
        if status[0]:
            raise RuntimeError(status[0])
    return destination


def read_checkpoint(directory, contract):
    directory = Path(directory)
    if contract is not None:
        contract.verify(DeployContract.read(directory / "deploy_contract.json"))
    state = torch.load(directory / "state.pt", map_location="cpu", weights_only=True)
    if state["schema_version"] != 1:
        raise ValueError("Unsupported training checkpoint schema")
    if contract is not None:
        contract.verify(DeployContract.from_dict(state["contract"]))
        upgrade_visual_config(state["config"])
    elif state["contract"] is not None:
        raise ValueError("Expected a SONIC alignment checkpoint")
    return state


def initialize_stage(directory, trainer):
    """Start a new curriculum stage from compatible EMA weights and a fresh data/optimizer clock."""
    source = read_checkpoint(directory, trainer.contract)
    current = asdict(trainer.cfg)
    if any(source["config"][key] != current[key] for key in ("grid", "codec", "model")):
        raise ValueError("Stage initialization requires matching grids, codecs and model architecture")
    options = StateDictOptions(full_state_dict=True, strict=True)
    for model in (trainer.model, trainer.ema):
        set_model_state_dict(bare(model), source["ema"], options=options)


def resume(directory, trainer):
    state = read_checkpoint(directory, trainer.contract)
    if state["config"] != asdict(trainer.cfg) or len(state["ranks"]) != trainer.rt.world:
        raise ValueError("Exact resume requires the saved experiment config and rank topology")
    options = StateDictOptions(full_state_dict=True, strict=True)
    set_state_dict(
        bare(trainer.model),
        trainer.optimizer,
        model_state_dict=state["model"],
        optim_state_dict=state["optimizer"],
        options=options,
    )
    set_model_state_dict(bare(trainer.ema), state["ema"], options=options)
    trainer.scheduler.load_state_dict(state["scheduler"])
    trainer.step = state["step"]
    rank = state["ranks"][trainer.rt.rank]
    trainer.cursor.load_state_dict(rank["cursor"])
    set_rng(rank["rng"], trainer.rt.device)

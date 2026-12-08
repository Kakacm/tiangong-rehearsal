from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import os
import random

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.distributed.fsdp import fully_shard


@dataclass(frozen=True)
class Runtime:
    device: torch.device
    rank: int
    world: int


def setup():
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    if torch.cuda.is_available():
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    if world > 1 and not dist.is_initialized():
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    return Runtime(device, rank, world)


def seed_all(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed % 2**32)


def wrap(model, rt, mode, *, find_unused=False):
    if mode not in ("ddp", "fsdp2"):
        raise ValueError("Expected ddp or fsdp2")
    if rt.world == 1:
        return model.to(rt.device)
    if mode == "ddp":
        return DistributedDataParallel(
            model.to(rt.device),
            device_ids=[rt.device.index] if rt.device.type == "cuda" else None,
            find_unused_parameters=find_unused,
        )
    for block in getattr(getattr(model, "dit", None), "blocks", ()):
        fully_shard(block)
    fully_shard(model)
    return model


def bare(model):
    return model.module if isinstance(model, DistributedDataParallel) else model


@contextmanager
def gradient_sync(model, last):
    if hasattr(model, "set_requires_gradient_sync"):
        model.set_requires_gradient_sync(last)
        try:
            yield
        finally:
            model.set_requires_gradient_sync(True)
    else:
        with model.no_sync() if isinstance(model, DistributedDataParallel) and not last else nullcontext():
            yield

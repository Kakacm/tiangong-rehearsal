import argparse
from dataclasses import asdict
from pathlib import Path

import msgpack
import numpy as np
import torch
import zmq

from ...sonic.config import load_sonic_config
from ..configs.schema import load_wam_config
from ..contracts.deploy_contract import DeployContract, ContractMismatchError
from ..contracts.tensors import WAMObservationBatch
from ..datasets.manifest import Normalization
from ..evaluation.offline_eval import load_predictor
from ..inference.rtc_buffer import WirePlan


_DTYPES = {"uint8": np.uint8, "bool": np.bool_, "int64": np.int64, "float32": np.float32, "bfloat16": np.uint16}


def pack(obj):
    def encode(x):
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"Unsupported wire type {type(x)}")
        t = x.detach().cpu().contiguous()
        dtype = str(t.dtype).split(".")[-1]
        if dtype not in _DTYPES:
            raise ValueError("Unsupported wire dtype")
        a = t.view(torch.uint16) if dtype == "bfloat16" else t
        return {"tensor": dtype, "shape": list(t.shape), "data": a.numpy().tobytes()}

    return msgpack.packb(obj, default=encode, use_bin_type=True)


def unpack(raw):
    def decode(d):
        if "tensor" not in d:
            return d
        dtype = d["tensor"]
        if dtype not in _DTYPES or len(d["shape"]) > 8 or any(type(n) is not int or n < 0 for n in d["shape"]):
            raise ValueError("Invalid wire tensor")
        a = np.frombuffer(d["data"], dtype=_DTYPES[dtype]).reshape(d["shape"]).copy()
        t = torch.from_numpy(a)
        return t.view(torch.bfloat16) if dtype == "bfloat16" else t

    return msgpack.unpackb(raw, raw=False, object_hook=decode)


def peer_contract(data):
    return DeployContract(**(data | {"drive_names": tuple(data["drive_names"])}))


class WAMServer:
    def __init__(self, predictor, bound, actual):
        bound.verify(actual)
        if bound.action_horizon != 50 or predictor.model.cfg.grid.horizon != 50:
            raise ContractMismatchError("S0 deployment requires the 50-step trained horizon")
        if predictor.model.cfg.codec.video not in ("wan", "wan21"):
            raise ContractMismatchError("Deployment requires the trained Wan video codec")
        self.predictor, self.contract = predictor, bound

    @classmethod
    def from_checkpoint(cls, cfg, directory, device):
        s = load_sonic_config(cfg.sonic_config)
        actual = DeployContract.from_files(
            s.body_checkpoint, s.head_hand_checkpoint, cfg.data.norm_stats, s.unified_checkpoint
        )
        bound = DeployContract.read(Path(directory) / "deploy_contract.json")
        bound.verify(actual)
        stats = Normalization.read(cfg.data.norm_stats, bound.norm_stats_sha256)
        predictor = load_predictor(cfg, directory, device, stats)
        predictor.prepare_for_serving()
        return cls(predictor, bound, actual)

    def handle(self, request):
        self.contract.verify(peer_contract(request["contract"]))
        mode = request["method"]
        if mode == "hello":
            return asdict(self.contract)
        dev = next(self.predictor.model.parameters()).device
        prefix = request["prefix_104"].to(dev)
        mask = request["observation"]["rtc_mask"].to(dev)
        if prefix.shape != (*mask.shape, 104):
            raise ValueError("Expected native SONIC prefix on the wire")
        smooth = self.predictor.bridge.convert(prefix).masked_fill(~mask[..., None], 0.0)
        obs = WAMObservationBatch(**request["observation"], rtc_prefix=smooth).to(dev)
        if mode == "warmup":
            self.predictor.predict_policy(obs)
            if self.predictor.model.cfg.rtc.cuda_graph:
                self.predictor.predict_policy(obs)
            return dict(ready=True)
        if mode == "policy":
            out = self.predictor.predict_policy(obs, decode_keyframe_rgb=request.get("keyframe", False))
            pkt = out.packet
            key = self.predictor.bridge.to_s0_packet(out.kf_motion[:, : self.predictor.bridge.dim])
            plan = WirePlan(
                pkt.tokens,
                pkt.head_hand_cmd_rad,
                key.tokens,
                key.head_hand_cmd_rad,
                torch.stack((pkt.subtask_progress, pkt.episode_progress), -1),
                torch.stack((pkt.subtask_done, pkt.task_done), -1),
            )
            return dict(anchor_ns=obs.anchor_ns.item(), plan=vars(plan), keyframe_rgb=out.keyframe_rgb)
        if mode == "world":
            trunk = request["action_104"]
            if trunk.shape != prefix.shape:
                raise ValueError("World requests require a native SONIC trunk")
            return vars(self.predictor.predict_world(obs, trunk))
        raise ValueError(f"Unknown inference method {mode}")

    def serve(self, endpoint, *, stop=None, ready=None, context=None):
        ctx = context or zmq.Context.instance()
        with ctx.socket(zmq.REP) as socket:
            socket.setsockopt(zmq.LINGER, 0)
            socket.bind(endpoint)
            if ready is not None:
                ready.set()
            while stop is None or not stop.is_set():
                if not socket.poll(50):
                    continue
                try:
                    result = {"ok": True, "result": self.handle(unpack(socket.recv()))}
                except (ValueError, KeyError, TypeError, RuntimeError) as e:
                    # Propagate a structured failure to the requesting controller.
                    result = {"ok": False, "type": type(e).__name__, "message": str(e)}
                socket.send(pack(result))


def main():
    p = argparse.ArgumentParser(description="Serve a contract-verified EMA checkpoint")
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--endpoint", default="tcp://127.0.0.1:5555")
    p.add_argument("--device", default="cuda")
    p.add_argument("--set", action="append", default=[])
    args = p.parse_args()
    server = WAMServer.from_checkpoint(load_wam_config(args.config, args.set), args.checkpoint, args.device)
    server.serve(args.endpoint)


if __name__ == "__main__":
    main()

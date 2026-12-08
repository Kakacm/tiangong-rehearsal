"""Drive a Newton or hardware plant through the same checkpoint-verified controller."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import time

import torch
import zmq

from ...tracking.mdp.actions import BodyAction
from ..contracts.deploy_contract import DeployContract, ContractMismatchError
from ..inference.rtc_buffer import RealTimeChunkBuffer, WirePlan
from .server import pack, unpack, peer_contract


class SonicClient:
    def __init__(self,cfg,sonic,stats_path,plant,endpoint,*,context=None):
        self.cfg,self.sonic,self.plant,self.endpoint=cfg,sonic,plant,endpoint
        self.device=next(sonic.parameters()).device
        self.contract=DeployContract.from_files(sonic.cfg.body_checkpoint,sonic.cfg.head_hand_checkpoint,stats_path)
        if (self.contract.norm_stats_sha256!=cfg.data.norm_stats_sha256 or tuple(plant.drives)!=self.contract.drive_names
                or cfg.grid.horizon!=self.contract.action_horizon):
            raise ContractMismatchError("S0 plant, normalization or horizon differs from deployment")
        self.context=context or zmq.Context.instance()
        self.contract.verify(peer_contract(self.rpc("hello")))
        self.buffer=RealTimeChunkBuffer(cfg.grid,cfg.rtc,self.device)
        self.action=BodyAction(plant)
        self.executor=ThreadPoolExecutor(max_workers=1)
        self.pending=self.future=self.last_command=self.hold_start=None
        self.last_action=torch.zeros(1,29,device=self.device)
        self.replans=0

    def rpc(self,method,**data):
        with self.context.socket(zmq.REQ) as socket:
            socket.setsockopt(zmq.LINGER,0)
            socket.connect(self.endpoint)
            socket.send(pack(dict(method=method,contract=asdict(self.contract),**data)))
            if not socket.poll(self.cfg.rtc.rpc_timeout_ms):
                raise TimeoutError("S1 inference request timed out")
            reply=unpack(socket.recv())
        if not reply["ok"]:
            error=ContractMismatchError if reply["type"]=="ContractMismatchError" else ValueError
            raise error(reply["message"])
        return reply["result"]

    def _payload(self,obs,request):
        fields=dict(vars(obs))
        fields["rtc_mask"]=request.mask
        # Only native 104D action tokens cross the transport, including the RTC prefix.
        fields.pop("rtc_prefix")
        return dict(observation=fields,prefix_104=request.prefix)

    def replan(self,obs,delay):
        if self.future is not None:
            raise RuntimeError("Previous replan still in flight")
        ns=obs.anchor_ns.item()
        self.pending=self.buffer.request(ns,delay)
        self.future=self.executor.submit(self.rpc,"policy",**self._payload(obs,self.pending))
        self.replans+=1

    def finish(self,ns,*,wait=False):
        if self.future is None or (not wait and not self.future.done()):
            return False
        result=self.future.result()
        if result["anchor_ns"]!=self.pending.anchor_ns:
            raise ValueError("S1 response anchor differs from request")
        plan=WirePlan(**{k:v.to(self.device) for k,v in result["plan"].items()})
        self.buffer.commit(self.pending,plan,ns)
        self.future=self.pending=None
        return True

    @torch.inference_mode()
    def command(self,ns,history):
        wire,hh=self.buffer.take(ns)
        body=self.sonic.step_controller_50hz(wire,history.to(self.device))
        cmd=self.action.command(body,0.,head_hand_commands=hh)
        if self.buffer.hold_since is not None and ns>=self.buffer.hold_since:
            if self.hold_start is None:
                self.hold_start=cmd if self.last_command is None else self.last_command
            alpha=min(1.,(1+(ns-self.buffer.hold_since)//self.cfg.grid.dt_ns)/self.cfg.rtc.hold_ticks)
            cmd=torch.lerp(self.hold_start,cmd,alpha)
        if not torch.isfinite(cmd).all() or (cmd<self.plant.lo).any() or (cmd>self.plant.hi).any():
            raise ValueError("Invalid 43-drive position command")
        self.last_action,self.last_command=body,cmd
        return cmd

    def run_50hz(self,read_observation,send_command,steps):
        """Hardware adapter supplies a stamped observation and consumes a bounded 43-vector in radians."""
        deadline=time.monotonic_ns()
        for i in range(steps):
            obs=read_observation(self.last_action)
            ns=obs.anchor_ns.item()
            if i%self.cfg.rtc.replan_ticks==0:
                self.replan(obs,self.cfg.rtc.latency_ticks if i else 0)
            if self.pending is not None and ns==self.pending.anchor_ns+self.pending.delay*self.cfg.grid.dt_ns:
                if i and not self.future.done():
                    raise TimeoutError("S1 missed the committed hardware handoff")
                self.finish(ns,wait=True)
            send_command(self.command(ns,obs.proprio))
            if i==0:
                deadline=time.monotonic_ns()
            deadline+=self.cfg.grid.dt_ns
            remaining=deadline-time.monotonic_ns()
            if remaining<0:
                raise TimeoutError("Missed 50 Hz hardware control deadline")
            time.sleep(remaining/1e9)

    def close(self):
        self.executor.shutdown(wait=True,cancel_futures=True)


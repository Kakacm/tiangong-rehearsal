"""Collect in Newton and train the shared SONIC policy with SuperMimic or released PPO."""

import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
import torch.distributed as dist

from ..asset import sha
from ..distributed import (
    broadcast_parameters,
    gather_values,
    reference_partition,
    weight_hash,
)
from ..env import TrackingEnv, physics_config
from ..learners.policy import ActorCriticPolicyLearner
from ..learners.replay_buffer import ReplayBuffer
from ..learners.world_model import WorldModelLearner
from ..mdp.curriculum import Curriculum
from ..models.dynamics import Dynamics
from ...sonic.supermimic import tracking_policy
from ..reference import OUT as REFERENCE_DIR
from ..reference import atomic_json
from ..sources import PACKAGE, package_sources
from ..tasks.domain_randomization import DomainRandomization
from ..tasks.reference_bank import select_reference_spans
from ..config.load import load_run_config, run_config_dict
from ..tasks.tiangong import TrackingTask
from .checkpoints import load_warm_start, save_checkpoint, verify_restored
from .collection import PhysicalCollector
from ..config.run import RunConfig
from .evaluation import evaluate
from .wandb_log import WandbLog
from .token_probe import BodyTokenProbe
from ..learners.encoder_gradient_probe import EncoderGradientProbe
from ..models.sonic import body_features


class TrackingRunner:
    """One physical environment and reference bank per rank. Both methods use the same evaluator."""

    def __init__(self, config, env, output, rank, workers, stream_seed, index_digest, spans, warm_start):
        self.config = config = load_run_config(config)
        self.rank = rank
        self.workers = workers
        self.out = output
        self.task = TrackingTask(env, config.task)
        weights, parent, source = warm_start
        training, held, long_held = spans
        self.long_heldout = [
            {key: record[key] for key in ("archive", "sha256", "split", "source", "vendor")} | span
            for record, span in long_held
        ]
        global_counts = {
            "spans": len(training),
            "windows": sum(span["windows"] for _, span in training),
            "sources": len({record["source"] for record, _ in training}),
        }
        training = reference_partition(training, rank, workers)
        print("rank", rank, "device", env.device, "loading training spans", len(training), flush=True)
        self.policy = tracking_policy(config).to(env.device)
        if config.algo.unified_config:
            self.task.paired_window_dir = self.policy.net.cfg.paired_window_dir
        self.bank = self.task.reference_bank(training)
        self.held = self.task.reference_bank(held)
        self.nominal = max(2, len(self.policy.encoders)) * len(held)
        if self.nominal >= env.count:
            raise ValueError("Need at least one randomized training lane")
        self.domain = DomainRandomization(env, self.nominal, stream_seed + 13)
        codec_digest = self._initialize_policy(weights, parent)
        broadcast_parameters(self.policy)
        self.initial_hash = weight_hash(self.policy)
        self.generator = torch.Generator(device=env.device).manual_seed(stream_seed + 11)
        self.start_iteration = source["iteration"] if source else 0
        self.curriculum = Curriculum(self.task.reward_manager, self.start_iteration)
        self.parent_steps = source["physical_steps"] if source else 0
        config.task.action.head_hand_checkpoint_sha256 = self.task.tokenizer_sha
        self.summary = self._initial_manifest(global_counts, codec_digest, index_digest)
        torch.cuda.reset_peak_memory_stats()
        self.summary["before"], self.tape = self._evaluate(record=True)
        self.summary["repeat_before"] = self._repeats(self.summary["before"])
        self._print_evaluation("baseline", self.summary["before"])
        self.collector = PhysicalCollector(self.task, self.bank, self.domain, stream_seed + 19, getattr(self.policy, "mixture", None))
        self._initialize_learners(weights, source)
        self.token_probe = None
        if self.task.action_mode == "body" and self.dynamics is not None:
            self.summary["diagnostic_initial_hashes"] = {
                "policy": self.initial_hash, "world": weight_hash(self.dynamics), "critic": weight_hash(self.critic)
            }
            self.summary["replay_placement"] = "host" if self.replay.host else "device"
        if self.task.action_mode == "body" and rank == 0:
            self.token_probe = BodyTokenProbe(self.held, self.policy, self.task.scale)
        self.encoder_gradient_probe = None
        if os.environ.get("TIANGONG_BODY_GRADIENT_PROBE") == "1":
            if self.task.action_mode != "body" or self.dynamics is None:
                raise ValueError("Gradient attribution needs the body token probe and the imagined actor")
            panel = body_features(self.token_probe.reference, self.token_probe.root).contiguous() if rank == 0 else None
            self.encoder_gradient_probe = EncoderGradientProbe(self.policy, self.actor_learner.actor_optimizers, panel)
            self.actor_learner.encoder_gradient_probe = self.encoder_gradient_probe
            self.summary["encoder_gradients"] = "four-rank mean before clipping; same-state one-step optimizer attribution"
        atomic_json(output / "setup.json", self.summary)
        self.wandb = WandbLog(config, self.summary, rank)

    def _initial_manifest(self, global_counts, codec_digest, index_digest):
        initial_path = self.out / "initial.pt"
        torch.save(self.policy.state_dict(), initial_path)
        return {
            "config": run_config_dict(self.config),
            "node": platform.node(),
            "gpu": torch.cuda.get_device_name(),
            "gpu_visibility": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "global_training": global_counts,
            "rank": self.rank,
            "workers": self.workers,
            "global_envs": self.config.algo.envs * self.workers,
            "policy_initial_hash": self.initial_hash,
            "reference_partition": "source-disjoint return bins within vendor",
            "torch": torch.__version__,
            "asset": self.task.env.meta["xml_sha256"],
            "code_sha256": {
                str(path.relative_to(PACKAGE)): sha(path) for path in package_sources()
            },
            "init_sha256": sha(initial_path),
            "reference_index": str((REFERENCE_DIR / "index.json").resolve()),
            "index_sha256": index_digest,
            "eval_panel_sha256": sha(self.config.eval.eval_panel) if self.config.eval.eval_panel else None,
            "physical_readback": self.domain.audit,
            "codec_sha256": codec_digest,
            "head_hand_checkpoint_sha256": self.task.tokenizer_sha,
            "model_features": {
                "history": 10,
                "proprio": self.policy.proprio_dim,
                "latent": self.policy.token_dim,
                "head_hand_token": getattr(self.policy, "head_hand_token_dim", 0),
                "context_per_slot": getattr(self.policy, "context_dim", 32),
                "hand_per_slot": 16 if self.task.action_mode == "passthrough" else 0,
                "rl_actions": self.policy.action_dim,
                "drives": 43,
                "wm_delta": 98,
            },
            "selection": self.bank.manifest,
            "heldout": self.held.manifest,
            "long_heldout": self.long_heldout,
        }

    def _initialize_policy(self, weights, parent):
        cfg = self.config
        if weights is not None:
            if parent["asset"] != self.task.env.meta["xml_sha256"]:
                raise ValueError("Warm-start physical asset differs")
            self.policy.load_state_dict(weights["policy"])
            return parent.get("codec_sha256")
        if cfg.algo.codec is not None:
            if cfg.task.action.mode != "passthrough":
                raise ValueError("Hand codec requires passthrough control")
            from ..calibration.hands import apply_codec

            codec = apply_codec(self.policy, cfg.algo.codec, self.task.device)
            if cfg.data.codec_splits and codec["cache_sha256"] != sha(cfg.data.codec_splits):
                raise ValueError("Wrong codec split")
            return sha(cfg.algo.codec)
        return None

    def _initialize_learners(self, weights, source):
        ctx_dim = self.domain.context.shape[1]
        device = self.task.device
        self.dynamics = None
        self.world_learner = None
        self.ppo = None
        if self.config.algo.method == "ppo":
            from ..learners.ppo import SonicPPO

            self.ppo = SonicPPO(self.policy, ctx_dim, device, self.task.critic_offset, self.config.task.observations.reset_offset_clamp)
            self.critic = self.ppo.value
            broadcast_parameters(self.critic)
            return
        self.dynamics = Dynamics(ctx_dim, width=self.config.algo.wm_width).to(device)
        self.actor_learner = ActorCriticPolicyLearner(self.policy, self.task, self.dynamics, ctx_dim)
        self.world_learner = WorldModelLearner(self.dynamics, device)
        self.critic = self.actor_learner.critic
        if weights is not None:
            self.dynamics.load_state_dict(weights["dynamics"])
            self.critic.load_state_dict(weights["critic"])
        broadcast_parameters(self.dynamics, self.critic)
        if weights is not None:
            verify_restored(
                weights, {"policy": self.policy, "critic": self.critic, "dynamics": self.dynamics}, self.rank
            )
            self.summary["warm_start"] = dict(**source, all_tensors_verified=True)
        self.summary["world_before"] = self.world_learner.diagnose(self.tape, self.domain.context)
        self.replay = ReplayBuffer(self.config.algo.buffer_steps, host=os.environ.get("TIANGONG_HOST_REPLAY") == "1")

    def _evaluate(self, record=False):
        return evaluate(
            self.task,
            self.held,
            self.policy,
            self.config.data.data_seed + 2,
            self.config.eval.eval_steps,
            record=record,
            quality=self.config.eval.eval_panel is not None,
        )

    def _repeats(self, first):
        if self.config.eval.eval_panel:
            # Timed panel measurements live in eval-*.json, each from independent simulator launches.
            return [first]
        return [first] + [self._evaluate() for _ in range(1, self.config.eval.eval_repeats)]

    @staticmethod
    def _print_evaluation(label, scores):
        print(
            label,
            [
                (branch, scores[branch]["mean_return"], scores[branch]["mean_survival_s"])
                for branch, summary in scores.items()
                if isinstance(summary, dict) and "mean_return" in summary
            ],
            flush=True,
        )

    def _collect(self, log_terms):
        steps = self.config.algo.ppo_steps if self.ppo is not None else self.config.algo.sm_steps
        log_std = self.ppo.log_std if self.ppo is not None else None
        rows = []
        for _ in range(steps):
            transition = self.collector.step(self.policy, 0.1, log_std, reward_terms=log_terms)
            if not transition["s1"].isfinite().all() or not transition["r"].isfinite().all():
                raise FloatingPointError("Nonfinite physical state or reward")
            rows.append(transition)
            if self.dynamics is not None:
                self.replay.add(transition)
                self.dynamics.norm_update(transition)
        self.physical_steps += self.config.algo.envs * steps * self.workers
        return rows

    def _end_phase(self, label, start):
        torch.cuda.synchronize()
        now = time.monotonic()
        self.phase_seconds[label] += now - start
        return now

    def _lr_factor(self, iteration):
        """Cosine decay from 1 to 0.1 between lr_decay_start and the final iteration."""
        cfg = self.config
        if not cfg.algo.lr_decay_start or iteration <= cfg.algo.lr_decay_start:
            return 1.0
        progress = min(1.0, (iteration - cfg.algo.lr_decay_start) / max(1, cfg.algo.iterations - cfg.algo.lr_decay_start))
        return 0.1 + 0.45 * (1 + math.cos(math.pi * progress))

    def _update(self, rows, iteration, phase_iteration, start):
        world_loss, policy_metric = None, None
        cfg = self.config
        if self.ppo is not None:
            policy_metric = self.ppo.update(rows, self.bank, self.generator)
        elif self.replay.total >= self.world_learner.window_states:
            for _ in range(cfg.algo.wm_updates):
                loss = self.world_learner.update(self.replay, cfg.algo.wm_batch, self.generator)
                self.world_updates += 1
            world_loss = float(loss)
            start = self._end_phase("world_model", start)
            if phase_iteration > cfg.algo.warmup:
                self.actor_lr = self.actor_learner.scale_actor_lr(self._lr_factor(iteration))
                check = self.gradient_evidence is None and phase_iteration >= cfg.algo.warmup + 8
                policy_metric, evidence = self.actor_learner.update(
                    self.replay, self.bank, cfg.algo.policy_batch, self.generator, check_grad=check
                )
                if evidence is not None:
                    self.gradient_evidence = evidence
                    atomic_json(self.out / "gradient.json", evidence)
        if policy_metric is not None:
            self.policy_updates += 1
        self._end_phase("policy_critic", start)
        if any(value is not None and not np.isfinite(value) for value in (world_loss, policy_metric)):
            raise FloatingPointError("Nonfinite learner metric")
        return world_loss, policy_metric

    def _record(self, iteration, rows, terms, world_loss, policy_metric):
        metrics = torch.stack(
            (
                torch.stack([row["r"] for row in rows]).mean(),
                torch.stack([row["fall"] for row in rows]).float().mean(),
            )
        )
        if self.workers > 1:
            dist.all_reduce(metrics)
            metrics /= self.workers
        record = {
            "iteration": iteration,
            "phys": self.physical_steps,
            "reward": float(metrics[0]),
            "terminal_fraction": float(metrics[1]),
            "wm": world_loss,
            "policy": policy_metric,
            "elapsed_s": time.monotonic() - self.train_start,
        }
        if self.dynamics is not None and self.config.algo.lr_decay_start:
            record["actor_lr"] = self.actor_lr
        if terms:
            values = torch.stack([torch.stack(series).mean() for series in terms.values()])
            if self.workers > 1:
                dist.all_reduce(values)
            record["reward_terms"] = dict(zip(terms, (values / self.workers).tolist()))
        if self.dynamics is not None and policy_metric is not None and self.task.fall_penalty:
            totals = self.actor_learner.imagined_reward_totals.clone()
            if self.workers > 1:
                dist.all_reduce(totals)
            record["imagined_surviving_reward"] = float(totals[0] / totals[1].clamp_min(1e-8))
        if self.start_iteration:
            record.update(
                phase_iteration=iteration - self.start_iteration, cumulative_phys=self.cumulative_steps
            )
        return record

    @property
    def cumulative_steps(self):
        return None if self.parent_steps is None else self.parent_steps + self.physical_steps

    def _save(self, filename, iteration, final=False):
        save_checkpoint(
            self.out / filename,
            iteration,
            self.cumulative_steps,
            self.policy,
            self.critic,
            self.dynamics,
            final=final,
            log_std=self.ppo.log_std if self.ppo is not None else None,
        )

    def _checkpoint_and_evaluate(self, iteration, phase_iteration):
        cfg = self.config
        first_update = 1 if self.ppo is not None else cfg.algo.warmup + 8
        verify = self.workers > 1 and phase_iteration == first_update
        if verify:
            hashes = gather_values(weight_hash(self.policy))
            if len(set(hashes)) != 1 or hashes[0] == self.initial_hash:
                raise RuntimeError(f"Policy update diverged or weights did not change: {hashes}")
            if self.rank == 0:
                atomic_json(
                    self.out / "synchronized_update.json",
                    {
                        "iteration": iteration,
                        "initial": self.initial_hash,
                        "policy_by_rank": hashes,
                        "global_steps": self.physical_steps,
                        "world_size": self.workers,
                    },
                )
        evaluate_now = cfg.eval.eval_every and (phase_iteration == first_update or iteration % cfg.eval.eval_every == 0)
        save_now = cfg.log.save_every and iteration % cfg.log.save_every == 0
        if self.rank == 0 and (verify or evaluate_now or save_now):
            self._save("checkpoint.pt", iteration)
        if evaluate_now:
            if self.rank == 0:
                # checkpoint.pt is overwritten at the next save; every evaluated policy stays replayable.
                snapshot = f"checkpoint-{iteration:06d}.pt"
                shutil.copyfile(self.out / "checkpoint.pt", self.out / snapshot)
                target = self.out / f"eval-{iteration:06d}.json"
                self._replay(
                    snapshot,
                    target,
                    cfg.eval.eval_steps,
                    cfg.eval.eval_repeats,
                    ["--panel", str(cfg.eval.eval_panel), "--quality", "--independent-repeats"] if cfg.eval.eval_panel else [],
                )
                self.wandb.evaluation(iteration, target)
                if cfg.eval.long_eval_steps and iteration % cfg.eval.long_eval_every == 0:
                    long_target = self.out / f"long-{iteration:06d}.json"
                    self._replay(snapshot, long_target, cfg.eval.long_eval_steps, 1, ["--long", "--quality"])
                    self.wandb.evaluation(iteration, long_target, prefix="long")
            if self.workers > 1:
                dist.barrier()

    def _replay(self, checkpoint, target, horizon, repeats, extra):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "tiangong_rehearsal.tracking.evaluate43",
                "--run",
                str(self.out),
                "--out",
                str(target),
                "--checkpoint",
                checkpoint,
                "--after-only",
                "--envs",
                str(max(self.nominal + 1, 32)),
                "--horizon",
                str(horizon),
                "--repeats",
                str(repeats),
                *extra,
            ],
            check=True,
        )

    def learn(self):
        cfg = self.config
        self.train_start = time.monotonic()
        self.phase_seconds = {"physics": 0.0, "world_model": 0.0, "policy_critic": 0.0}
        self.physical_steps = self.world_updates = self.policy_updates = self.peak_device_bytes = 0
        self.gradient_evidence = None
        self.actor_lr = self.actor_learner.lr if self.dynamics is not None else None
        with (self.out / "training.jsonl").open("w", buffering=1) as log:
            for iteration in range(self.start_iteration + 1, cfg.algo.iterations + 1):
                phase_iteration = iteration - self.start_iteration
                log_terms = cfg.log.reward_terms_every and (
                    phase_iteration == 1 or iteration % cfg.log.reward_terms_every == 0
                )
                terms = {} if log_terms else None
                start = time.monotonic()
                curriculum = self.curriculum.apply(iteration)
                rows = self._collect(terms)
                start = self._end_phase("physics", start)
                world_loss, policy_metric = self._update(rows, iteration, phase_iteration, start)
                free, total = torch.cuda.mem_get_info()
                self.peak_device_bytes = max(self.peak_device_bytes, total - free)
                record = self._record(iteration, rows, terms, world_loss, policy_metric)
                record["curriculum"] = curriculum
                if self.token_probe is not None:
                    record["token"] = self.token_probe.record(self.policy, self.bank, rows[-1])
                if self.encoder_gradient_probe is not None and self.rank == 0:
                    record["encoder_gradient"] = self.encoder_gradient_probe.metrics
                log.write(json.dumps(record, allow_nan=False) + "\n")
                self.wandb.train(record, self.phase_seconds)
                if iteration == 1 or iteration % 10 == 0:
                    print("training", json.dumps(record), flush=True)
                self._checkpoint_and_evaluate(iteration, phase_iteration)
        self.curriculum.restore()
        return time.monotonic() - self.train_start

    def finish(self, train_time, wall_start):
        summary = self.summary
        summary["after"] = self._evaluate()
        summary["repeat_after"] = self._repeats(summary["after"])
        if self.world_learner is not None:
            summary["world_after"] = self.world_learner.diagnose(self.tape, self.domain.context)
            summary["gradient"] = self.gradient_evidence
        for module in (self.policy, self.critic, self.dynamics):
            if module is not None and not all(torch.isfinite(p).all() for p in module.parameters()):
                raise FloatingPointError("Nonfinite parameters")
        summary.update(
            phase_s=self.phase_seconds,
            phys_steps=self.physical_steps,
            steps_per_s=self.physical_steps / train_time,
            train_s=train_time,
            wall_s=time.monotonic() - wall_start,
            torch_peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            device_peak_mib=self.peak_device_bytes / 2**20,
            policy_updates=self.policy_updates,
            world_updates=self.world_updates,
            pushes=self.domain.push_count,
        )
        self._save("final.pt", self.config.algo.iterations, final=True)
        atomic_json(self.out / "result.json", summary)
        self._print_evaluation("after", summary["after"])
        self.wandb.finish(summary)


def run(args: RunConfig):
    from isaaclab.app import launch_simulation

    wall_start = time.monotonic()
    workers = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    device = f"cuda:{int(os.environ.get('LOCAL_RANK', '0'))}"
    torch.cuda.set_device(device)
    if workers > 1:
        dist.init_process_group("nccl", device_id=torch.device(device))
    try:
        output = args.log.out if rank == 0 else args.log.out / "ranks" / f"rank{rank}"
        output.mkdir(parents=True, exist_ok=True)
        if (output / "result.json").exists() or (output / "training.jsonl").exists():
            raise FileExistsError(f"Select a fresh run directory: {output}")
        torch.manual_seed(args.algo.seed)
        torch.set_num_threads(2)
        torch.set_float32_matmul_precision("high")
        stream_seed = args.algo.seed + rank * 100003
        sim = physics_config(device)
        index_path = REFERENCE_DIR / "index.json"
        index_digest = sha(index_path)
        warm_start = load_warm_start(args, index_digest)
        spans = select_reference_spans(json.loads(index_path.read_bytes()), args.span_selection, index_digest)
        with launch_simulation(sim, {"device": device}):
            env = TrackingEnv(sim, args.algo.envs, seed=stream_seed, servo=args.task.servo)
            runner = TrackingRunner(
                args, env, output, rank, workers, stream_seed, index_digest, spans, warm_start
            )
            del warm_start, spans
            train_time = runner.learn()
            runner.finish(train_time, wall_start)
    finally:
        if workers > 1:
            dist.destroy_process_group()

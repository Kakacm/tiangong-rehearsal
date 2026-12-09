"""Load and verify the policy, critic and dynamics of a previous SuperMimic run."""

import json
import os

import torch

from ..asset import sha
from ..config.load import load_run_config


def warm_start(path, expected_sha):
    digest = sha(path)
    if expected_sha and digest != expected_sha:
        raise ValueError("Warm-start checkpoint fingerprint mismatch")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    iteration = int(checkpoint["iteration"])
    if iteration < 1 or not all(
        isinstance(checkpoint.get(k), dict) for k in ("policy", "critic", "dynamics")
    ):
        raise ValueError("Expected a trained SuperMimic policy, critic and dynamics")
    parent = json.loads((path.parent / "setup.json").read_bytes())
    total = checkpoint.get("cumulative_phys")
    log = path.parent / "training.jsonl"
    if total is None and log.is_file():
        with log.open() as stream:
            for line in stream:
                if line.endswith("\n"):
                    row = json.loads(line)
                    if row["iteration"] == iteration:
                        total = row.get("cumulative_phys", row["phys"])
                        break
    info = {
        "checkpoint": str(path),
        "sha256": digest,
        "iteration": iteration,
        "physical_steps": total,
        "restored": ["policy", "critic", "dynamics"],
        "fresh": ["optimizers", "replay", "sampling_bins", "simulator", "rng"],
    }
    return checkpoint, parent, info


def pad_body_controller(state, new_inputs):
    """Keep the v3 controller columns in place. New head/hand inputs follow the original history."""
    key = "control.module.0.weight"
    old = state[key]
    if old.ndim != 2 or new_inputs <= old.shape[1]:
        raise ValueError("Expected a wider conditioned controller")
    return state | {key: torch.nn.functional.pad(old, (0, new_inputs - old.shape[1]))}


def strip_head_hand_tokens(state, base_inputs, token_dim):
    """Drop retired head/hand token columns while keeping body and measured servo history weights."""
    key = "control.module.0.weight"
    old = state[key]
    if old.ndim != 2 or old.shape[1] <= base_inputs + token_dim:
        raise ValueError("Expected a token-conditioned body controller")
    trimmed = torch.cat((old[:, :base_inputs], old[:, base_inputs + token_dim :]), dim=1)
    return state | {key: trimmed}


def load_warm_start(config, index_digest):
    if config.algo.warm_start is None:
        if config.algo.warm_start_sha256:
            raise ValueError("--warm-start-sha256 needs a checkpoint")
        return None, {}, None
    if config.algo.method != "sm" or config.algo.codec:
        raise ValueError("SuperMimic warm-start loads the codec inside the policy")
    weights, parent, receipt = warm_start(config.algo.warm_start, config.algo.warm_start_sha256)
    if receipt["iteration"] >= config.algo.iterations:
        raise ValueError("--iterations is the cumulative budget and must exceed the saved iteration")
    saved = load_run_config(parent)
    if saved.task.action.mode != config.task.action.mode:
        raise ValueError("Warm-start model configuration differs for action_mode")
    for key in ("fsq", "token_norm", "full_width", "wm_width", "hand_geometry"):
        if getattr(saved.algo, key) != getattr(config.algo, key):
            raise ValueError(f"Warm-start model configuration differs for {key}")
    if config.task.action.mode == "passthrough" and saved.algo.context_dim != config.algo.context_dim:
        raise ValueError("Warm-start context_dim differs; a full controller must use its saved token layout")
    conditioned = config.task.observations.head_hand_conditioning
    saved_conditioned = saved.task.observations.head_hand_conditioning
    if saved_conditioned and not conditioned:
        raise ValueError("Cannot discard learned head/hand inputs on warm start")
    if config.algo.unified_config:
        from ...sonic.config import load_sonic_config
        from ...wam.tokenizers.sonic_bridge import SonicBridge

        anchor = load_sonic_config(config.algo.unified_config)
        if weights.get("action_layout") != SonicBridge.layout or weights.get("body_sha256") != anchor.body_sha256:
            raise ValueError("Unified warm-start action layout or body anchor differs")
    elif config.task.action.mode == "body":
        from ..models.sonic import BODY, BODY_PROPRIO, HEAD_HAND_TOKEN_DIM, HISTORY, SLOT_DIM, TOKEN_SLOTS
        from ..tasks.state import proprio_dim

        key = "control.module.0.weight"
        base_inputs = TOKEN_SLOTS * SLOT_DIM + HISTORY * BODY_PROPRIO
        saved_tokens = saved_conditioned and saved.task.action.head_hand == "decoder"
        target_tokens = conditioned and config.task.action.head_hand == "decoder"

        def controller_width(task, use_tokens):
            frames = 1 if task.observations.current_head_hand_state else HISTORY
            servo_dim = proprio_dim(BODY, task.observations.head_hand_conditioning) - BODY_PROPRIO
            return base_inputs + frames * servo_dim + HEAD_HAND_TOKEN_DIM * int(use_tokens)

        old_inputs = controller_width(saved.task, saved_tokens)
        new_inputs = controller_width(config.task, target_tokens)
        if weights["policy"][key].shape[1] != old_inputs:
            raise ValueError("Parent body controller input width differs from its configuration")
        if conditioned and not saved_conditioned:
            weights["policy"] = pad_body_controller(weights["policy"], new_inputs)
            receipt["zero_padded_controller_columns"] = new_inputs - old_inputs
        elif saved_tokens and not target_tokens:
            weights["policy"] = strip_head_hand_tokens(weights["policy"], base_inputs, HEAD_HAND_TOKEN_DIM)
            receipt["stripped_head_hand_token_columns"] = HEAD_HAND_TOKEN_DIM
        source_current = saved.task.observations.current_head_hand_state
        target_current = config.task.observations.current_head_hand_state
        if saved_conditioned and source_current != target_current:
            if not target_current:
                raise ValueError("Cannot expand a single-frame servo controller on warm start")
            old = weights["policy"][key]
            servo_width = new_inputs - base_inputs
            weights["policy"] = weights["policy"] | {key: torch.cat((old[:, :base_inputs], old[:, -servo_width:]), 1)}
            receipt["stripped_servo_history_columns"] = old.shape[1] - new_inputs
        if saved_conditioned and target_tokens and not saved_tokens:
            raise ValueError("Cannot add head/hand token columns on warm start from a direct-control body run")
    if parent["index_sha256"] != index_digest:
        raise ValueError("Warm-start reference index differs")
    return weights, parent, receipt


def verify_restored(weights, models, rank):
    for name, model in models.items():
        if any(
            not torch.equal(tensor.detach().cpu(), weights[name][key])
            for key, tensor in model.state_dict().items()
        ):
            raise RuntimeError(f"Warm-start tensor mismatch in {name} on rank {rank}")


def save_checkpoint(path, iteration, physical_steps, policy, critic, dynamics, *, final=False, log_std=None):
    payload = {
        "iteration": iteration,
        "cumulative_phys": physical_steps,
        "policy": policy.state_dict(),
        "critic": critic.state_dict(),
        "dynamics": None if dynamics is None else dynamics.state_dict(),
    }
    if hasattr(policy, "net") and hasattr(policy.net, "cfg"):
        payload.update(body_sha256=policy.net.cfg.body_sha256, action_layout=policy.net.bridge.layout)
    if final:
        payload["log_std"] = None if log_std is None else log_std.detach()
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)

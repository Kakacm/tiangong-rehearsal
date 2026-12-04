"""Per-sample SONIC reconstruction, pre-quantization alignment and latent cycle losses."""

import torch

AUX = {"recon": 0.01, "align": 1.0, "cycle": 1.0}


def visible_mean(error, visible):
    """Average over observed hand slots. A fully hidden pair contributes zero."""
    weights = visible.to(error.dtype)
    return (weights * error).sum(-1) / weights.sum(-1).clamp_min(1)


def token_losses(target, reconstructed, robot_latent, human_latent, cycled):
    return {
        "recon": (reconstructed - target).square().mean((-1, -2)),
        "align": (robot_latent - human_latent).square().mean((-1, -2)),
        "cycle": (cycled - robot_latent).square().mean((-1, -2)),
    }


def observed_latent_mse(prediction, target, visible, context_dim):
    """Every context coordinate and only observed hand coordinates vote in this sample's MSE."""
    error = (prediction - target).square()
    context = error[..., :context_dim].sum((-1, -2))
    hand = (error[..., context_dim:].sum(-1) * visible).sum(-1)
    count = error.shape[-2] * context_dim + (error.shape[-1] - context_dim) * visible.sum(-1)
    return (context + hand) / count


def passthrough_losses(
    kinematics, encode_robot, ref, target, robot_latent, human_latent, robot_token, human_token
):
    """Both branches see the same targets. Only the human branch masks unobserved hands."""
    visible = ref["human"][..., -2:].bool()
    hand_target = ref["next_hand"].unflatten(-1, (2, 6))
    robot_hand = kinematics.next_hands(robot_token).unflatten(-1, (2, 6))
    human_hand = kinematics.next_hands(human_token).unflatten(-1, (2, 6))
    robot_hand_error = (robot_hand - hand_target).square().mean((-1, -2))
    human_hand_error = (human_hand - hand_target).square().mean(-1)
    hand_loss = 0.5 * (robot_hand_error + visible_mean(human_hand_error, visible & ref["next_visible"]))

    context_dim = kinematics.context_dim
    human_hand_token = human_token[..., context_dim:]
    observed_token = torch.cat(
        (
            human_token[..., :context_dim],
            torch.where(visible[..., None], human_hand_token, human_hand_token.detach()),
        ),
        -1,
    )
    human_motion = kinematics(observed_token)
    robot_motion = kinematics(robot_token)
    observed = visible.unsqueeze(-2) & ref["window_visible"]
    joint_weights = observed.repeat_interleave(6, dim=-1).to(target.dtype)
    weights = torch.ones_like(target)
    weights[..., 31:43] = joint_weights  # hand positions in the 43-drive reference
    weights[..., 74:86] = joint_weights  # hand velocities
    human_error = ((human_motion - target).square() * weights).sum((-1, -2)) / weights.sum(
        (-1, -2)
    ).clamp_min(1)
    reconstruction = 0.5 * ((robot_motion - target).square().mean((-1, -2)) + human_error)
    return {
        "recon": reconstruction,
        "align": observed_latent_mse(robot_latent, human_latent, visible, context_dim),
        "cycle": observed_latent_mse(encode_robot(human_motion), robot_latent, visible, context_dim),
        "hand_next": hand_loss,
    }

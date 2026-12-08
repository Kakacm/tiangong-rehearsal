import torch


def masked_mean(value, mask):
    weights = mask.reshape(*mask.shape, *([1] * (value.ndim - mask.ndim))).expand_as(value)
    return (value * weights).sum() / weights.sum().clamp_min(1)


def alignment_losses(policy, batch, modality):
    cfg = policy.cfg
    ok = batch["motion_ok"]
    valid = ok.all(-1)
    robot = batch["robot"]
    with torch.no_grad():
        teacher = policy.anchor.robot(robot.contiguous())
    h, hand = policy.encoders[modality](batch[modality], batch.get(modality + "_hand"))
    z = policy.code(h)
    recon = policy.anchor.kin(z.contiguous())
    cycle = policy.anchor.robot(recon.contiguous())
    terms = {
        "align": masked_mean((h - teacher).square(), valid),
        "cycle": masked_mean((cycle - teacher).square(), valid),
        "recon": masked_mean((recon - robot).square(), ok),
    }
    if hand is not None:
        visible = batch["hand_visible"]
        if visible.ndim == 3:
            visible = visible[:, :2].all(dim=1)
        mask = torch.cat((valid[:, None].expand(-1, 2), visible.repeat_interleave(6, -1) & valid[:, None]), -1)
        terms["hh"] = masked_mean((hand - batch["hh_target"]).abs(), mask)
    if modality == "smpl" and policy.smpl_kin is not None and "smpl_pose" in batch:
        terms["smpl_recon"] = masked_mean((policy.smpl_kin(z.contiguous()) - batch["smpl_pose"]).square(), ok)
    return sum(getattr(cfg, key) * val for key, val in terms.items()), terms

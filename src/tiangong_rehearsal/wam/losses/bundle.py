import torch

from .flow_matching import expand_time, mean_valid
from .motion_fk import motion_loss, fk_consistency
from .progress import progress_loss


class WAMLossBundle:
    def __init__(self, cfg, stats, sonic, bridge):
        self.cfg, self.stats, self.sonic, self.bridge = cfg, stats, sonic, bridge

    def __call__(self, pred, flow, batch):
        p, target = pred.velocity, flow.velocity
        with torch.autocast(batch.obs.proprio.device.type, enabled=False):
            terms = dict(
                act=mean_valid((p.action.float() - target.action).square(), flow.action_mask),
                kf_vis=mean_valid((p.kf_vis.float() - target.kf_vis).square(), batch.has_kf_vis),
                kf_mot=mean_valid((p.kf_mot.float() - target.kf_mot).square(), batch.has_kf_mot),
                fut_vis=mean_valid((p.fut_vis.float() - target.fut_vis).square(), batch.has_fut_vis),
                mot=motion_loss(pred, batch, self.stats),
                prog=progress_loss(pred.prog_logits, batch),
            )
            if self.cfg.loss.fk and pred.robot_motion is not None:
                clean = flow.noisy.action - expand_time(flow.times.action, p.action) * p.action.float()
                terms["fk"] = fk_consistency(
                    clean,
                    pred.robot_motion,
                    flow.action_mask & batch.robot_motion_mask,
                    self.sonic,
                    self.bridge,
                    self.stats,
                )
            total = sum(getattr(self.cfg.loss, k) * v for k, v in terms.items())
            if not torch.isfinite(total):
                raise FloatingPointError("Nonfinite WAM objective")
        return total, terms

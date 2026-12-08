import torch
from torch.nn import functional as F
from .flow_matching import mean_valid


def progress_loss(logits, batch):
    x = logits.float()
    mask = torch.stack((batch.has_subtask, torch.ones_like(batch.has_subtask)), -1)
    progress = F.smooth_l1_loss(x[:, :2].sigmoid(), batch.progress, reduction="none")
    done = F.binary_cross_entropy_with_logits(x[:, 2:], batch.done, reduction="none")
    return sum(mean_valid(progress[:, i] + done[:, i], mask[:, i]) for i in range(2))

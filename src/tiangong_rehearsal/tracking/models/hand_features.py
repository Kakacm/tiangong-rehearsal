"""Optical landmarks in a shared left/right palm convention."""

import torch
import torch.nn.functional as F


def hand_shapes(human):
    sides = human[..., 9:-2].unflatten(-1, (2, 63))
    rel = sides[..., :60].unflatten(-1, (20, 3))
    # Unit palm axes from index, middle and pinky MCPs. Both hands use a common palm convention.
    x = F.normalize(rel[..., 4, :] - rel[..., 16, :], dim=-1, eps=1e-6)
    mid = rel[..., 8, :]
    y = F.normalize(mid - (mid * x).sum(-1, keepdim=True) * x, dim=-1, eps=1e-6)
    z = torch.linalg.cross(x, y) * rel.new_tensor([-1.0, 1.0])[:, None]
    local = rel @ torch.stack((x, y, z), -1)
    return torch.cat((12 * local.flatten(-2), sides[..., 60:], human[..., -2:, None]), -1)


def retarget_shapes(human):
    """Palm axes, ten unit bones and pinch used to fit the reference, all from current optical landmarks."""
    sides = human[..., 9:-2].unflatten(-1, (2, 63))
    points = sides[..., :60].unflatten(-1, (20, 3))
    forward = F.normalize(points[..., [4, 8, 12, 16], :].mean(-2), dim=-1, eps=1e-6)
    across = points[..., 4, :] - points[..., 16, :]
    lateral = F.normalize(across - forward * (forward * across).sum(-1, keepdim=True), dim=-1, eps=1e-6)
    chirality = points.new_tensor([-1.0, 1.0])[:, None].expand_as(forward[..., :1])
    normal = torch.linalg.cross(forward, lateral) * chirality
    palm = points @ torch.stack((forward, lateral, normal), -1)
    base = palm[..., [1, 4, 8, 12, 16], :]
    middle = palm[..., [2, 5, 9, 13, 17], :]
    tip = palm[..., [3, 7, 11, 15, 19], :]
    bones = F.normalize(torch.cat((middle - base, tip - middle), -2), dim=-1, eps=1e-6)
    pinch = 25 * (tip[..., 0, :] - tip[..., 1, :])
    return torch.cat(
        (
            12 * palm.flatten(-2),
            bones.flatten(-2),
            pinch,
            pinch.norm(dim=-1, keepdim=True),
            sides[..., 60:],
            human[..., -2:, None],
            chirality,
        ),
        -1,
    )

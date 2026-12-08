import torch


def attention_mask(groups, valid_keys, prefix=0):
    """SDPA boolean keep mask, indexed [batch, head, query, key]."""
    return (groups[prefix:,None] >= groups[None,:])[None,None] & valid_keys[:,None,None,:]


def rotary_angles(positions, head_dim):
    # Match Wan's time / row / column split. Action rows use the time axis.
    spatial = head_dim//6
    widths = (head_dim//2-2*spatial,spatial,spatial)
    phases = []
    for axis,width in enumerate(widths):
        freq = 10000.**(-torch.arange(width,device=positions.device,dtype=torch.float32)/max(1,width))
        phases.append(positions[:,axis:axis+1].float()*freq)
    theta = torch.cat(phases,-1)
    return theta.cos(),theta.sin()


def rotate(x, angles):
    cos,sin = angles
    a,b = x.float().unflatten(-1,(-1,2)).unbind(-1)
    return torch.stack((a*cos-b*sin,a*sin+b*cos),-1).flatten(-2).to(x.dtype)


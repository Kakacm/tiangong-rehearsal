"""Data-parallel updates and episode-disjoint reference partitions for torchrun."""
from collections import defaultdict
import hashlib

import torch
import torch.distributed as dist


def size():
    return dist.get_world_size() if dist.is_initialized() else 1


def reference_partition(selection, rank, workers):
    if workers == 1:
        return selection
    # Balance one-second reset bins within each vendor. Keep each source on one disk reader.
    groups = defaultdict(lambda: defaultdict(list))
    for record, span in selection:
        groups[record["vendor"]][record["source"]].append((record,span))
    owner = {}
    for vendor, episodes in sorted(groups.items()):
        counts = {source:sum((s["windows"]-1+49)//50 for _,s in spans)
                  for source,spans in episodes.items()}
        totals = [0]*workers
        for source, count in sorted(counts.items(), key=lambda item:(-item[1],item[0])):
            lane = min(range(workers),key=totals.__getitem__)
            totals[lane] += count
            owner[vendor,source] = lane
    return [(r,s) for r,s in selection if owner[r["vendor"],r["source"]] == rank]


@torch.no_grad()
def broadcast_parameters(*modules):
    if size() > 1:
        for module in modules:
            for tensor in module.state_dict().values():
                dist.broadcast(tensor,src=0)


@torch.no_grad()
def average_gradients(parameters, sample_count=None):
    workers = size()
    if workers == 1:
        return
    grads = [p.grad for p in parameters if p.grad is not None]
    packed = torch.cat([g.reshape(-1) for g in grads])
    if sample_count is None:
        dist.all_reduce(packed)
        packed.div_(workers)
    else:
        # The final critic minibatch on each rank can have a different number of live samples.
        count = packed.new_tensor(float(sample_count))
        packed.mul_(count)
        dist.all_reduce(count)
        dist.all_reduce(packed)
        packed.div_(count)
    chunks = packed.split([g.numel() for g in grads])
    torch._foreach_copy_(grads,[x.view_as(g) for g,x in zip(grads,chunks)])


def optimizer_step(upstream, optimizers, loss, parameters, max_norm, clip=0., count=None):
    params = list(parameters)
    if size() == 1:
        return upstream._optimize_step(optimizers,loss,params,max_norm,clip)
    for opt in optimizers:
        opt.zero_grad(set_to_none=True)
    loss.backward()
    average_gradients(params,count)
    norm = torch.nn.utils.clip_grad_norm_(params,max_norm)
    if clip:
        torch.nn.utils.clip_grad_value_(params,clip)
    for opt in optimizers:
        opt.step()
    return norm


def weight_hash(module):
    digest = hashlib.sha256()
    for name, p in module.named_parameters():
        digest.update(name.encode())
        digest.update(p.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def gather_values(value):
    if size()==1:
        return [value]
    result=[None]*size()
    dist.all_gather_object(result,value)
    return result

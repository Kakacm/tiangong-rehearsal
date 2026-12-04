from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tiangong_rehearsal.tracking.distributed import average_gradients, reference_partition
from tiangong_rehearsal.tracking.models.dynamics import Moments


def test_reference_shards_preserve_sources_and_every_window():
    spans = [({"vendor":str(v),"source":f"{v}-{i}"},{"start":j,"windows":13*(i+1)+j})
             for v in range(2) for i in range(24) for j in range(2)]
    partitions = [reference_partition(spans,i,4) for i in range(4)]
    keys = lambda part:{(r["source"],s["start"]) for r,s in part}
    assert set.union(*(keys(p) for p in partitions)) == keys(spans)
    all_sources = [{r["source"] for r,_ in p} for p in partitions]
    assert sum(map(len,all_sources)) == 48
    assert sum(len(p) for p in partitions) == len(spans)
    assert all({r["vendor"] for r,_ in p} == {"0","1"} for p in partitions)


def _worker(rank, store):
    dist.init_process_group("gloo",init_method=f"file://{store}",world_size=2,rank=rank)
    try:
        param=torch.nn.Parameter(torch.zeros(3))
        (param.sum()*(rank+1)).backward()
        average_gradients([param],sample_count=1+rank*2)
        torch.testing.assert_close(param.grad,torch.full_like(param,1.75))
        stats=Moments(2)
        local=torch.arange(4,dtype=torch.float32).reshape(2,2)+4*rank
        stats.update(local)
        all_x=torch.arange(8,dtype=torch.float32).reshape(4,2)
        torch.testing.assert_close(stats.mean,all_x.mean(0))
        torch.testing.assert_close(stats.var,all_x.var(0,unbiased=False))
        assert stats.count.item()==4
    finally:
        dist.destroy_process_group()


def test_gradient_and_moments_match_global_batch(tmp_path: Path):
    mp.spawn(_worker,args=(str(tmp_path/"dist"),),nprocs=2,join=True)

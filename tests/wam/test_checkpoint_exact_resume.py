from dataclasses import replace
import pytest
import torch

from tiangong_rehearsal.wam.trainer.train_loop import Trainer
from tiangong_rehearsal.wam.trainer.distributed import Runtime
from tiangong_rehearsal.wam.trainer.checkpoint import save_checkpoint, resume
from tiangong_rehearsal.wam.contracts.deploy_contract import DeployContract


def test_exact_twenty_steps(episode,device,tmp_path):
    cfg=episode.cfg
    cfg.model=replace(cfg.model,hidden_size=64,heads=4,layers=2,ffn_dim=128)
    cfg.train=replace(cfg.train,steps=20,grad_accum=2,batch_size=1,ema_decay=.95)
    cfg.rtc.train_prefix=True
    rt=Runtime(device,0,1)
    a=Trainer(cfg,episode,episode.sonic,rt)
    for _ in range(10):
        a.update()
    path=save_checkpoint(tmp_path,a)
    for _ in range(10):
        expected=a.update()
    end=save_checkpoint(tmp_path,a)
    b=Trainer(cfg,episode,episode.sonic,rt)
    resume(path,b)
    assert b.step==10 and b.cursor.draw==20
    for _ in range(10):
        actual=b.update()
    for key in expected:
        assert abs(actual[key]-expected[key])<1e-5
    for left,right in ((a.model,b.model),(a.ema,b.ema)):
        for p,q in zip(left.parameters(),right.parameters(),strict=True):
            torch.testing.assert_close(p,q,rtol=0,atol=1e-6)
    assert a.scheduler.state_dict()==b.scheduler.state_dict()
    assert a.cursor.state_dict()==b.cursor.state_dict()
    for folder in (path,end):
        a.contract.verify(DeployContract.read(folder/"deploy_contract.json"))
    with pytest.raises(OSError):
        save_checkpoint(tmp_path,a)



@pytest.mark.parametrize("mode",["ddp","fsdp2"])
@pytest.mark.skipif(torch.cuda.device_count()<2,reason="Two-rank CUDA integration requires two visible GPUs")
def test_torchrun_resume(episode,tmp_path,mode):
    import subprocess
    import sys
    from pathlib import Path
    from tiangong_rehearsal.wam.datasets.episode_dataset import flatten_batch
    torch.save([flatten_batch(episode[i]) for i in range(len(episode))],tmp_path/"paired.pt")
    worker=Path(__file__).with_name("distributed_resume_worker.py")
    subprocess.run([sys.executable,"-m","torch.distributed.run","--standalone","--nproc-per-node=2",
                    str(worker),mode,str(tmp_path)],check=True,timeout=240)


def test_ema_offline_metrics_and_images(episode,device,tmp_path):
    from tiangong_rehearsal.wam.evaluation.offline_eval import load_predictor
    cfg=episode.cfg
    cfg.model=replace(cfg.model,hidden_size=64,heads=4,layers=2,ffn_dim=128)
    rt=Runtime(device,0,1)
    a=Trainer(cfg,episode,episode.sonic,rt)
    a.update()
    metrics,kf,future=a.validate(episode,episode.video)
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    assert {"kf_psnr","world_ssim","wrist_mm","task_done_f1","fsq_match"} <= metrics.keys()
    assert kf.shape[-3:]==(3,224,320) and future.shape[2]==8
    path=save_checkpoint(tmp_path,a)
    restored=load_predictor(cfg,path,device,episode.stats)
    for p,q in zip(a.ema.parameters(),restored.model.parameters(),strict=True):
        assert torch.equal(p,q)

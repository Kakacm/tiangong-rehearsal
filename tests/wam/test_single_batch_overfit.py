import pytest
import torch

from tiangong_rehearsal.wam.datasets.episode_dataset import collate_windows
from tiangong_rehearsal.wam.models.wam_model import WAMModel
from tiangong_rehearsal.wam.losses.flow_matching import training_inputs
from tiangong_rehearsal.wam.losses.bundle import WAMLossBundle


@pytest.mark.parametrize("episode", ["physical"], indirect=True)
def test_single_batch_bf16_overfit(episode, device, record_property):
    torch.manual_seed(123)
    cfg = episode.cfg
    model = WAMModel(cfg).to(device)
    batch = collate_windows([episode[0], episode[1]]).to(device)
    # Freeze the flow realization so each evaluation measures the same regression problem.
    flow = training_inputs(batch, cfg, torch.Generator(device=device).manual_seed(9))
    assert flow.action_mask.any()
    loss_fn = WAMLossBundle(cfg, episode.stats, episode.sonic, episode.bridge)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, betas=(cfg.train.beta1, cfg.train.beta2))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 150, eta_min=cfg.train.lr * 0.1)
    for step in range(151):
        with torch.autocast(device.type, dtype=torch.bfloat16):
            pred = model(flow.obs, flow.noisy, flow.times)
        total, terms = loss_fn(pred, flow, batch)
        if step == 0:
            initial = {k: v.detach().item() for k, v in terms.items()}
            initial_loss = total.item()
        if step < 150:
            opt.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.max_norm, error_if_nonfinite=True)
            opt.step()
            schedule.step()
    record_property("initial_loss", initial_loss)
    record_property("final_loss", total.item())
    assert total.item() < 0.1 * initial_loss, (initial_loss, total.item())
    for head in ("act", "kf_vis", "kf_mot", "fut_vis", "mot", "prog"):
        assert torch.isfinite(terms[head]) and terms[head].item() < 0.25 * initial[head], (head, initial, terms)

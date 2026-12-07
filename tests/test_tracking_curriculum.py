from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from fixtures.make_reward_golden import cpu_env
from tiangong_rehearsal.tracking.config.curriculum import CurriculumCfg, Schedule
from tiangong_rehearsal.tracking.config.load import load_run_config, run_config_dict
from tiangong_rehearsal.tracking.config.presets import BodyV3, BodyV4, run_preset
from tiangong_rehearsal.tracking.learners.policy import imagined_push
from tiangong_rehearsal.tracking.mdp.curriculum import Curriculum
from tiangong_rehearsal.tracking.mdp.manager import RewardManager
from tiangong_rehearsal.tracking.tasks.domain_randomization import draw_push
from tiangong_rehearsal.tracking.tasks.state import state
from tiangong_rehearsal.tracking.tasks.tiangong import TrackingTask


def test_schedules_and_final_configuration():
    for shape in ("linear", "cosine"):
        s = Schedule(2, 1, 2, 6, shape)
        assert [s(i) for i in (-1, 2, 4, 6, 10)] == [2, 2, 1.5, 1, 1]
    assert [Schedule(2, 1, 3, 3)(i) for i in (2, 3, 4)] == [2, 1, 1]
    with pytest.raises(ValueError):
        Schedule(2, 1, 3, 2)
    cfg = run_preset("body_v4")
    assert load_run_config(run_config_dict(cfg)) == cfg
    assert cfg.task.rewards == BodyV3().rewards
    assert cfg.task.terminations == BodyV3().terminations
    assert cfg.task.observations.reset_offset_clamp == 1.5
    for bad in (CurriculumCfg(drift_limit=Schedule(2, 1)), CurriculumCfg(push_scale=Schedule(1, 2)),
                CurriculumCfg(reward_scale={"unknown": Schedule(0, 1)}),
                CurriculumCfg(reward_scale={"right_arm": Schedule(1, 2)})):
        with pytest.raises(ValueError):
            replace(cfg.task, curriculum=bad)


def test_shared_reward_max_weights_and_relative_clock():
    cfg = BodyV4()
    cfg.curriculum.relative = True
    cfg.curriculum.reward_scale = {"left_leg": Schedule(2, 1, 0, 10)}
    base = cfg.rewards["left_leg"].weight
    manager = RewardManager(cfg)
    curriculum = Curriculum(manager, start_iteration=12000)
    assert manager.reward_max == 13 + base
    for iteration in [12005, 12005, 12010, 12000]:
        values = curriculum.apply(iteration)
        assert manager.terms["left_leg"].weight == base*values["reward_scale"]["left_leg"]
        assert manager.reward_max == 13 + base
    assert manager.cfg.terminations.drift_limit == 1.5 and manager.push_scale == 0
    assert cfg.rewards["left_leg"].weight == base and cfg.terminations.drift_limit == .5
    curriculum.restore()
    assert manager.cfg == cfg and manager.push_scale == 1.0
    assert RewardManager(BodyV3()).reward_max == 13


def test_drift_fall_in_physical_and_imagined_batches():
    task = TrackingTask(cpu_env(), BodyV4())
    curriculum = Curriculum(task.reward_manager)
    q = task.neutral[None]
    p, R = torch.tensor([[1., 0., 1.]]), torch.eye(3)[None]
    s = state(p, R, p*0, p*0, q, q*0)
    g = task.imagined_geom(s)
    arr = {k: v.expand(2, *v.shape[1:]) for k, v in g.items()}
    bank = SimpleNamespace(arr=arr | dict(q=q.expand(2, -1), root_p=p.expand(2, -1), root_R=R.expand(2, -1, -1)))
    for iteration, expect in ((0, False), (8000, True), (8100, True)):
        curriculum.apply(iteration)
        for batch in ((1,), (3, 1)):
            s1 = s.expand(*batch, -1)
            geom = task.imagined_geom(s1)
            f = torch.zeros(batch, dtype=torch.long)
            a = torch.zeros(*batch, 29)
            _, fall, _, terms = task.reward(s1, geom, geom, bank, f, a, a, True, torch.zeros(1, 2))
            assert (fall == expect).all() and (terms["fall_event"] == -float(expect)).all()


def test_physical_and_imagined_push_amplitudes():
    timer = torch.tensor([1, 2, 1, 3])
    def generator():
        return torch.Generator().manual_seed(43)
    full = draw_push(4, generator(), "cpu")
    for scale in (0., .5, 1.):
        physical = draw_push(4, generator(), "cpu", scale)
        assert torch.equal(physical, full * scale)
        assert torch.equal(imagined_push(timer, 0, generator(), scale), physical * (timer == 1)[:, None])

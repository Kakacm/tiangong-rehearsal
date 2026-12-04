"""Regression coverage for recursive source packaging and paired evaluation after the package split."""

from types import SimpleNamespace

import pytest
import torch

from tiangong_rehearsal.tracking.runners.evaluation_metrics import EvaluationMetrics
from tiangong_rehearsal.tracking.sources import package_sources
from tiangong_rehearsal.tracking.tasks.state import state


def test_source_manifest_covers_nested_packages_and_excludes_local_environments(tmp_path):
    paths = (
        "train.py",
        "runners/__init__.py",
        "runners/training.py",
        "learners/__init__.py",
        "learners/nested/__init__.py",
        "learners/nested/update.py",
        ".venv/__init__.py",
        ".sources/__init__.py",
        "private_cache/other.py",
    )
    for name in paths:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()
    (tmp_path / "vendor_link").symlink_to(tmp_path / "learners", target_is_directory=True)
    assert {p.relative_to(tmp_path).as_posix() for p in package_sources(tmp_path)} == set(paths[:6])


def test_paired_clip_metrics_count_contact_and_reward_only_until_each_lanes_first_fall():
    identity = torch.eye(3)
    origin = torch.zeros(2, 3)
    zeros = torch.zeros(2, 43)
    bank = SimpleNamespace(
        starts=[0],
        manifest=[{"vendor": "test", "source": "episode"}],
        arr={
            "human": torch.ones(4, 2),
            "root_p": torch.zeros(4, 3),
            "root_R": identity.expand(4, 3, 3),
            "tips": torch.zeros(4, 2, 2, 3),
            "cr": identity.expand(4, 3, 3),
            "q": torch.zeros(4, 43),
        },
    )
    metrics = EvaluationMetrics(bank, origin[:, :2])
    packed = state(origin, identity.expand(2, 3, 3), origin, origin, zeros, zeros)
    for frame in (1, 2, 3):
        alive = torch.tensor([frame == 1, True])
        tip = torch.zeros(2, 2, 2, 3)
        tip[..., 0] = frame / 1000
        geometry = {"tips": tip, "cr": identity.expand(2, 3, 3)}
        indices = torch.full((2,), frame)
        metrics.record_terms({"score": torch.full((2,), float(frame))}, packed, indices, alive)
        metrics.observe(packed, geometry, indices, None, alive, torch.ones(2, 1))
    summary, traces = metrics.summarize(
        torch.tensor([1.0, 6.0]), torch.tensor([1.0, 3.0]), torch.tensor([False, True]), trace=True
    )
    robot, human = summary["robot"]["episodes"][0], summary["human"]["episodes"][0]
    assert robot["contact_tip_p95_mm"] == pytest.approx(1)
    assert human["contact_tip_p95_mm"] == pytest.approx(3)
    assert (robot["contact_steps"], human["contact_steps"]) == (1, 3)
    assert robot["free_tip_p95_mm"] is None
    assert traces["alive"].tolist() == [[True, True], [False, True], [False, True]]
    assert summary["robot"]["mean_return_by_term"] == {"score": 1.0}
    assert summary["human"]["mean_return_by_term"] == {"score": 6.0}

import torch
import pytest

from tiangong_rehearsal.wam.datasets.subtask_keyframe import bind_subtask


def test_three_contiguous_subtasks_and_t1_only():
    clock = torch.arange(200) * 20_000_000
    bounds = [(0, 60), (60, 140), (140, 200)]
    steps = [dict(kind="subtask", start_frame=a, end_frame_exclusive=b, boundary_frame=b - 1) for a, b in bounds]
    labels = [bind_subtask(int(t), clock, steps) for t in clock]
    assert all(a.progress[1] <= b.progress[1] for a, b in zip(labels, labels[1:]))
    for a, b in bounds:
        assert {v.keyframe for v in labels[a:b]} == {b - 1}
        assert labels[a].progress[0] == 0 and labels[b - 1].progress[0] == 1
        assert all(v.has_subtask for v in labels[a:b])
        assert [v.done[0] for v in labels[a:b]] == [int(i >= b - 6) for i in range(a, b)]
    assert [v.done[1] for v in labels] == [int(i >= 194) for i in range(200)]
    t1 = bind_subtask(int(clock[80]), clock, [])
    assert not t1.has_subtask and t1.keyframe == 199 and t1.done[1] == 0
    with pytest.raises(ValueError):
        bind_subtask(0, clock, [steps[0], steps[0]])

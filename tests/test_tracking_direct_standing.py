from types import SimpleNamespace

import torch

from tiangong_rehearsal.tracking.tasks.reference_bank import ReferenceMotionBank
from tiangong_rehearsal.tracking.tasks.standing_v5 import DirectReferenceBank, DirectStandingV5
from tiangong_rehearsal.tracking.tasks.tiangong import TrackingTask


def test_raw_reference_window_supplies_zero_compatibility_inputs(monkeypatch):
    bank = DirectReferenceBank.__new__(DirectReferenceBank)
    monkeypatch.setattr(ReferenceMotionBank, "window", lambda *args: {"q": torch.ones(2, 10, 43)})
    window = bank.window(torch.tensor([1, 2]))
    assert window["head_hand_tokens"].shape == (2, 40)
    assert window["head_hand_tokens"].count_nonzero() == 0


def test_preview_stops_at_each_valid_end_and_only_applies_to_neck(monkeypatch):
    bank = DirectReferenceBank.__new__(DirectReferenceBank)
    bank.ends = torch.tensor([3, 9])
    bank.manifest = [{"samples": 6}, {"samples": 6}]
    bank.arr = {"q": torch.arange(12.0)[:, None].expand(-1, 43)}
    bank.prepare_preview()
    monkeypatch.setattr(TrackingTask, "drive_command", lambda self, a, off, bank, f, w, h: bank.arr["q"][f].clone())
    task = DirectStandingV5.__new__(DirectStandingV5)
    task.gain = 0
    task.env = SimpleNamespace(lo=torch.full((43,), -15.0), hi=torch.full((43,), 15.0))
    cmd = task.drive_command(None, 0, bank, torch.tensor([2, 6]), None, None)
    for j in range(43):
        assert cmd[:, j].tolist() == ([3.0, 8.0] if j in (29, 30) else [2.0, 6.0])

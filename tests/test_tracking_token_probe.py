import pytest
import torch

from tiangong_rehearsal.tracking.learners.replay_buffer import ReplayBuffer
from tiangong_rehearsal.tracking.models.sonic import BodySonic
from tiangong_rehearsal.tracking.runners.token_probe import BodyTokenProbe


class Held:
    starts = torch.tensor([0, 70])
    ends = torch.tensor([65, 140])

    @staticmethod
    def window(frames):
        phase = frames.float()[:, None, None] * .13 + torch.arange(10)[None, :, None]
        return {
            "q": phase.sin().expand(-1, -1, 43),
            "qd": phase.cos().expand(-1, -1, 43),
            "root_R": torch.eye(3).expand(len(frames), 10, 3, 3),
        }


def test_probe_swaps_only_reference_and_detects_constant_code():
    policy = BodySonic(quantized=True, small=True)
    probe = BodyTokenProbe(Held(), policy, torch.ones(29))
    ref, root, hist = probe.reference, probe.root, probe.history
    with torch.no_grad():
        # Ensure this fixture uses multiple bins, including across clips.
        policy.robot.module[-1].weight.mul_(100)
        a = policy.commands(ref, root, hist)[0]
        b = policy.commands({k: v.roll(-1, 0) for k, v in ref.items()}, root, hist)[0]
    stats = probe.measure(policy, ref, root, hist)
    assert stats["distinct_tokens"] > 1 and stats["swap_ref_arm_rms_rad"] > 0
    assert stats["swap_action_rms"] == pytest.approx((a - b).square().mean().sqrt().item(), abs=1e-8)
    with torch.no_grad():
        policy.robot.module[-1].weight.zero_()
        policy.robot.module[-1].bias.fill_(20)
    stats = probe.measure(policy, ref, root, hist)
    assert stats["distinct_tokens"] == 1 and stats["varying_dims"] == 0
    assert stats["abs_ge_10_fraction"] == stats["outer_bin_fraction"] == 1
    assert stats["swap_action_rms"] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="checks CPU/GPU transfer")
def test_host_replay_matches_resident_ring_across_wraps():
    device = torch.device("cuda")
    resident, host = ReplayBuffer(11), ReplayBuffer(11, host=True)
    for i in range(22):
        row = {"done": torch.arange(32, device=device) % 7 == i % 7, "f": torch.arange(32, device=device) + i * 32}
        resident.add(row)
        host.add(row)
    assert host.arr["done"].is_cuda and not host.arr["f"].is_cuda
    batches = []
    for replay in (resident, host):
        time, env = replay.sample(80, 4, torch.Generator(device=device).manual_seed(233))
        batches.append(replay.fields(time, env, ("done", "f")))
    for k in batches[0]:
        assert batches[1][k].is_cuda
        torch.testing.assert_close(batches[0][k], batches[1][k], atol=0, rtol=0)

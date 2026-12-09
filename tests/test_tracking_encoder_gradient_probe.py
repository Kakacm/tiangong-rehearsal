import copy

import torch

from tiangong_rehearsal.tracking.learners.encoder_gradient_probe import EncoderGradientProbe
from tiangong_rehearsal.tracking.models.sonic import BodySonic
from tiangong_rehearsal.third_party.supermimic import learner_utils


def test_attribution_preserves_actor_step_and_splits_one_step_effect():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(27)
    plain = BodySonic(quantized=True, small=True).to(device)
    watched = copy.deepcopy(plain)
    features = torch.randn(6, 10, 64, device=device)
    history = torch.randn(6, 930, device=device)

    def optimizers(net):
        if device == "cpu":
            return [torch.optim.Adam(net.parameters(), lr=2e-4)]
        return learner_utils.build_optimizers([net], 2e-4, (0.9, 0.95), device=device)

    opts = [optimizers(net) for net in (plain, watched)]
    probe = EncoderGradientProbe(watched, opts[1], features)
    for step in range(3):
        for net, opt in zip((plain, watched), opts):
            h = net.robot(features)
            token = net.code(h)
            track = net.control(torch.cat((token.flatten(1), history), 1)).mean()
            recon = .01 * (net.kin(token) - features).square().mean()
            if step == 2:
                track = 0 * track
            if net is watched:
                probe.before(track, recon)
                predicted = probe.trial(probe.expected)
            learner_utils._optimize_step(opt, track + recon, list(net.parameters()), 1.0, 0.1)
            if net is watched:
                probe.after()
                torch.testing.assert_close(predicted, probe.values(net.robot), atol=5e-7, rtol=2e-6)
        for a, b in zip(plain.parameters(), watched.parameters()):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        m = probe.metrics
        assert m["clipped_grad_split_max_error"] < 1e-6
        assert m["recon_encoder_l2"] > 0
        assert abs(m["actual_mean_abs_delta"] - sum(m[f"{k}_mean_abs_delta"] for k in ("carry","track","recon"))) < 1e-7
    assert m["track_encoder_l2"] == 0 and abs(m["track_mean_abs_delta"]) < 1e-7

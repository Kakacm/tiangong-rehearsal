import numpy as np
import pytest
from tiangong_rehearsal.wam.reference import LiveHandReference, TokenPlan, control_joints, group_ends, reference_window


def clock(n):
    return np.rint(np.arange(n) * (1e9/30)).astype(np.int64)


def segment(n=81):
    names = ["floating_base", *reversed(control_joints())]
    q = np.zeros((n, len(names)+6))
    q[:, 3] = 1
    q[:, 7:] = np.arange(n)[:, None] * 0.01 + np.arange(len(names)-1)
    hands = np.ones((n, 2, 21, 3))
    visible = np.ones((n, 2), bool)
    visible[3:22, 1] = False
    hands[~visible] = np.nan
    cam = np.tile(np.eye(4), (n, 1, 1))
    return dict(joint_names=np.array(names), qpos=q, hands_human_camera=hands, hands_valid=visible,
                hands_fit_valid=visible.copy(), human_camera_world=cam, robot_camera_world=cam,
                tips_robot_camera=np.ones((n, 2, 2, 3)), robot_action_ok=np.ones(n, bool),
                frame_index=np.arange(200, 200+n), timestamp_ns=clock(n), metadata=dict(shard="s", episode_id="e"))


def test_offline_occlusion_uses_one_target_and_reference_only_inputs():
    s = segment()
    w = reference_window(s, 5)
    r = w.robot["joint_rad"]
    assert r.shape == (49, 43)
    np.testing.assert_array_equal(w.targets["joint_rad"], r[1:])
    assert not w.targets["human_visible"][0, 1]
    assert w.targets["human_visible"][-1, 1]
    assert w.targets["paired_alignment_ok"].all()
    joint = "elbow_yaw_r_joint"
    expected = s["qpos"][6:54, s["joint_names"].tolist().index(joint)+6]
    np.testing.assert_array_equal(w.targets["joint_rad"][:, control_joints().index(joint)], expected)
    assert expected[0] != expected[10]
    assert not w.human["points"][:17, 1].any()
    assert w.human["last_age_s"][1] == pytest.approx((clock(6)[5]-clock(6)[2])*1e-9)

    def human_encoder(inputs):
        assert "joint_rad" not in inputs and "q_actual" not in inputs
        assert len(inputs["points"]) == 49
        return inputs["points"][-1, 1, 0, 0] + np.arange(6)[:, None]

    codes = w.encode("human", human_encoder).tokens
    s["q_actual"] = np.full_like(s["qpos"], 100.)
    s["qpos"] = s["qpos"] + 2  # even altering robot *reference labels* cannot leak into E_human
    np.testing.assert_array_equal(reference_window(s, 5).encode("human", human_encoder).tokens, codes)
    s["hands_human_camera"][53, 1, 0, 0] += 4
    np.testing.assert_array_equal(reference_window(s, 5).encode("human", human_encoder).tokens[0], codes[0]+4)


def test_window_respects_admitted_run_and_no_reappearance():
    s = segment()
    s["robot_action_ok"][17] = False
    s["hands_valid"][18:, 1] = False
    s["hands_fit_valid"][18:, 1] = False
    with pytest.raises(ValueError):
        reference_window(s, 0)
    w = reference_window(s, 18)
    assert w.human["last_age_s"][1] == -1.
    assert np.isfinite(w.targets["joint_rad"]).all()
    assert not w.targets["human_visible"][:, 1].any()
    assert not w.targets["paired_alignment_ok"].any()


@pytest.mark.parametrize("h", [40, 48, 50])
def test_preview_uses_physical_clock_and_exposes_terminal_tail(h):
    times = clock(h+1)
    ends = group_ends(h)
    tokens = np.arange(len(ends)-1)[:, None]
    p = TokenPlan.from_tokens(("s", "e", 10), times, tokens, terminal=True)
    before = p.at(times[8]-1)
    assert (before.current.item(), before.following.item()) == (0, 1)
    assert before.lookahead_s == pytest.approx((times[16]-times[8]+1)*1e-9)
    boundary = p.at(times[8])
    assert (boundary.current.item(), boundary.following.item(), boundary.phase) == (1, 2, 0.)
    assert boundary.lookahead_s == pytest.approx((times[24]-times[8])*1e-9)
    if h == 50:
        assert p.at(times[40]).following_frames == 2
    tail = p.at(times[-1]-1)
    assert tail.current_frames == h-ends[-2] and tail.following_frames == 0
    assert not tail.following.any() and tail.lookahead_s == pytest.approx(1e-9)
    with pytest.raises(IndexError):
        p.at(times[-1])
    live = TokenPlan.from_tokens(p.segment, times, tokens)
    with pytest.raises(LookupError):
        live.at(times[ends[-2]])


def test_replan_commits_previously_advertised_next_token():
    times = clock(60)
    groups = np.arange(6)[:, None]
    previous = TokenPlan.from_tokens(("s", "e", 2), times[:49], groups)
    new = TokenPlan.from_tokens(previous.segment, times[8:57], groups+10)
    switched = previous.replan(new).at(times[8])
    np.testing.assert_array_equal(switched.current, previous.at(times[8]-1).following)
    np.testing.assert_array_equal(switched.following, groups[1]+10)
    with pytest.raises(ValueError):
        previous.replan(TokenPlan.from_tokens(("s", "other", 2), times[8:57], groups))
    with pytest.raises(ValueError):
        previous.replan(TokenPlan.from_tokens(previous.segment, times[7:56], groups))


def test_unknown_live_hand_holds_last_issued_reference_and_resets():
    q0 = np.full((2, 13), 0.25)
    live = LiveHandReference(q0, np.full_like(q0, 2.))
    visible = np.array([True, False])
    q = np.stack((q0[0]+0.03, np.full(13, np.nan)))
    first = live.step(q, visible, .02)
    np.testing.assert_array_equal(first[0], q[0])
    np.testing.assert_array_equal(first[1], q0[1])
    missing = np.full_like(q0, np.nan)
    np.testing.assert_array_equal(live.step(missing, np.zeros(2, bool), .02), first)
    back = live.step(np.ones_like(q0), np.ones(2, bool), .02)
    np.testing.assert_allclose(back-first, .04)
    live.reset(q0)
    np.testing.assert_array_equal(live.step(missing, np.zeros(2, bool), .02), q0)

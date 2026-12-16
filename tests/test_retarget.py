from pathlib import Path

import mujoco
import numpy as np
import pytest

from hwbc import retarget as rt_mod

XML = Path(__file__).resolve().parents[1] / "assets" / "g1" / "g1_nomesh.xml"


@pytest.fixture(scope="module")
def g1():
    m = mujoco.MjModel.from_xml_path(str(XML))
    return m, m.keyframe("knees_bent").qpos.copy()


def test_scale_targets_keeps_directions_and_sets_lengths():
    rng = np.random.default_rng(1)
    parents = [-1, 0, 1, 0, 3]
    human = rng.normal(size=(6, 5, 3))
    robot_rest = rng.normal(size=(5, 3))
    out, ratios = rt_mod.scale_targets(human, robot_rest, parents)
    for k, p in enumerate(parents):
        if p < 0:
            continue
        h = human[:, k] - human[:, p]
        o = out[:, k] - out[:, p]
        cos = np.sum(h * o, -1) / (np.linalg.norm(h, axis=-1) * np.linalg.norm(o, axis=-1))
        np.testing.assert_allclose(cos, 1.0, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(o, axis=-1), ratios[k] * np.linalg.norm(h, axis=-1))
        expected_ratio = np.linalg.norm(robot_rest[k] - robot_rest[p]) / np.linalg.norm(h, axis=-1).mean()
        assert np.isclose(ratios[k], expected_ratio)


def test_scale_targets_identity_when_same_skeleton():
    parents = [-1, 0, 1]
    pose = np.array([[0, 0, 1.0], [0, 0.1, 0.9], [0, 0.1, 0.5]])
    human = np.repeat(pose[None], 3, 0)
    out, ratios = rt_mod.scale_targets(human, pose, parents)
    np.testing.assert_allclose(ratios, 1.0)
    np.testing.assert_allclose(out, human)


def test_rotvec_error():
    R = np.eye(3)
    np.testing.assert_allclose(rt_mod.rotvec_error(R, R), 0, atol=1e-12)
    a = 0.4
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    np.testing.assert_allclose(rt_mod.rotvec_error(Rz, np.eye(3)), [0, 0, a], atol=1e-9)


def test_level_frame():
    R = rt_mod.level_frame_from_heading(np.array([1.0, 1.0, -0.5]))
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(R[:, 2], [0, 0, 1])
    np.testing.assert_allclose(R[:, 0], np.array([1, 1, 0]) / np.sqrt(2))


def test_ik_recovers_reachable_pose_within_limits(g1):
    m, qd = g1
    cfg = rt_mod.IKConfig(iters=60, w_root_rot=0, w_foot_rot=0, w_posture=0, w_smooth=0, posture_extra=())
    rt = rt_mod.Retargeter(m, qd, cfg)
    rng = np.random.default_rng(0)
    q = qd.copy()
    q[7:] += rng.uniform(-0.3, 0.3, m.nq - 7)
    q[0] += 0.1
    rt.clamp(q)
    targets = rt.keypoints(q)
    sol = rt.solve_frame(qd, targets, np.eye(3), [np.eye(3)] * 2)
    err = np.linalg.norm(rt.keypoints(sol) - targets, axis=1)
    assert err.max() < 0.01
    j = sol[7:]
    lim = rt.limited
    assert np.all(j[lim] >= rt.jnt_lo[lim] - 1e-9) and np.all(j[lim] <= rt.jnt_hi[lim] + 1e-9)


def test_ik_respects_limits_for_unreachable_target(g1):
    m, qd = g1
    rt = rt_mod.Retargeter(m, qd, rt_mod.IKConfig(iters=30))
    targets = rt.keypoints(qd)
    targets[3] += np.array([0.0, 2.0, 1.0])  # left ankle far out of reach
    sol = rt.solve_frame(qd, targets, np.eye(3), [np.eye(3)] * 2)
    j = sol[7:]
    lim = rt.limited
    assert np.all(j[lim] >= rt.jnt_lo[lim] - 1e-9) and np.all(j[lim] <= rt.jnt_hi[lim] + 1e-9)


def test_finite_diff_qvel_constant_velocity(g1):
    m, qd = g1
    dt = 0.02
    qs = np.stack([qd.copy() for _ in range(5)])
    for t in range(5):
        qs[t, 0] += 0.5 * dt * t  # 0.5 m/s forward
        qs[t, 7] += 1.0 * dt * t  # 1 rad/s on the first joint
    v = rt_mod.finite_diff_qvel(m, qs, dt)
    np.testing.assert_allclose(v[:, 0], 0.5, atol=1e-9)
    np.testing.assert_allclose(v[:, 6], 1.0, atol=1e-9)

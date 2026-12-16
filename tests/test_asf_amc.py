from pathlib import Path

import numpy as np
import pytest

from hwbc import asf_amc

DATA = Path(__file__).resolve().parents[1] / "data" / "cmu"


@pytest.fixture(scope="module")
def clip():
    skel = asf_amc.parse_asf((DATA / "02.asf").read_text())
    frames = asf_amc.parse_amc((DATA / "02_01.amc").read_text())
    return skel, frames


def test_euler_is_rotation():
    rng = np.random.default_rng(0)
    for _ in range(20):
        R = asf_amc.euler_xyz(*rng.uniform(-np.pi, np.pi, 3))
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(R), 1.0)


def test_euler_order_matches_static_xyz():
    a, b, c = 0.3, -0.7, 1.1
    R = asf_amc.euler_xyz(a, b, c)
    np.testing.assert_allclose(R, asf_amc.rot_z(c) @ asf_amc.rot_y(b) @ asf_amc.rot_x(a))


def test_axis_change_is_proper_rotation():
    assert np.isclose(np.linalg.det(asf_amc.CMU_TO_ZUP), 1.0)
    # CMU up (y) becomes world up (z)
    np.testing.assert_allclose(asf_amc.CMU_TO_ZUP @ [0, 1, 0], [0, 0, 1])


def test_parse_counts(clip):
    skel, frames = clip
    assert len(skel.bones) == 31  # root + 30 bones in the CMU skeleton
    assert len(frames) == 343
    assert skel.bones["lfemur"].parent == "lhipjoint"
    assert skel.bones["lfemur"].dof == ["rx", "ry", "rz"]


def test_fk_preserves_bone_lengths(clip):
    skel, frames = clip
    fk = asf_amc.forward_kinematics(skel, frames[100])
    for name in ("lfemur", "ltibia", "rhumerus", "rradius"):
        b = skel.bones[name]
        seg = np.linalg.norm(fk[name][0] - fk[b.parent][0])
        assert np.isclose(seg, b.length * skel.length_scale, rtol=1e-6)  # ASF directions are unit to ~1e-7


def test_fk_plausible_human(clip):
    skel, frames = clip
    fk = asf_amc.forward_kinematics(skel, frames[0])
    root_z = fk["root"][0][2]
    assert 0.8 < root_z < 1.15  # pelvis height in metres, Z-up
    assert fk["head"][0][2] > root_z + 0.4
    assert fk["ltoes"][0][2] < 0.15 and fk["rtoes"][0][2] < 0.15
    leg = np.linalg.norm(fk["lfemur"][0] - fk["lhipjoint"][0]) + np.linalg.norm(fk["ltibia"][0] - fk["lfemur"][0])
    assert 0.7 < leg < 1.0


def test_clip_moves_forward(clip):
    skel, frames = clip
    pos = asf_amc.clip_positions(skel, frames[::40], ["root"])
    horizontal = np.linalg.norm(pos[-1, 0, :2] - pos[0, 0, :2])
    assert horizontal > 1.5  # a walking clip, ~2.9 s long

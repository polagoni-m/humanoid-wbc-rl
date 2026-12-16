"""Retarget a CMU MoCap clip (ASF/AMC) to the Unitree G1 and report its quality.

  python -m scripts.retarget_clip --asf data/cmu/02.asf --amc data/cmu/02_01.amc

Outputs:
  results/retarget/<clip>_reference.npz  (qpos, qvel at 50 Hz; robot reference)
  results/retarget/<clip>_metrics.json   (retargeting error and sanity metrics)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from hwbc import asf_amc
from hwbc.retarget import (FOOT_BODIES, HUMAN_TOES, KEYPOINTS, LEG_SEGMENTS, PARENTS, IKConfig, Retargeter,
                           finite_diff_qvel, level_frame_from_heading, retarget_metrics, scale_targets)

MODEL = Path(__file__).resolve().parents[1] / "assets" / "g1" / "g1_nomesh.xml"


def load_model():
    m = mujoco.MjModel.from_xml_path(str(MODEL))
    q_default = m.keyframe("knees_bent").qpos.copy()
    return m, q_default


def human_clip(asf_path, amc_path, fps_in, fps_out, max_seconds):
    skel = asf_amc.parse_asf(Path(asf_path).read_text())
    frames = asf_amc.parse_amc(Path(amc_path).read_text())
    names = [h for _, h in KEYPOINTS] + list(HUMAN_TOES)
    pos = asf_amc.clip_positions(skel, frames, names)
    rots = asf_amc.clip_root_rotations(skel, frames)
    t_in = np.arange(len(frames)) / fps_in
    T_out = int(min(t_in[-1], max_seconds) * fps_out) + 1
    t_out = np.arange(T_out) / fps_out
    pos_o = np.stack([[np.interp(t_out, t_in, pos[:, k, a]) for a in range(3)] for k in range(pos.shape[1])])
    pos_o = pos_o.transpose(2, 0, 1)
    rot_o = Slerp(t_in, Rotation.from_matrix(rots))(t_out).as_matrix()
    return skel, pos_o, rot_o, len(frames)


def canonicalize(pos, rot):
    """Move the clip so the root starts at the origin (xy) facing +x."""
    hips = pos[0, KEYPOINTS.index(("left_hip_roll_link", "lhipjoint"))] - pos[0, KEYPOINTS.index(("right_hip_roll_link", "rhipjoint"))]
    left = np.array([hips[0], hips[1], 0.0])
    left /= np.linalg.norm(left)
    fwd = np.cross(left, [0, 0, 1.0])  # left x up = forward... ensure facing: y-axis = left
    yaw = np.arctan2(fwd[1], fwd[0])
    Rz = Rotation.from_euler("z", -yaw).as_matrix()
    origin = np.array([pos[0, 0, 0], pos[0, 0, 1], 0.0])
    pos = (pos - origin) @ Rz.T
    rot = Rz[None] @ rot
    return pos, rot


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--asf", default="data/cmu/02.asf")
    p.add_argument("--amc", default="data/cmu/02_01.amc")
    p.add_argument("--fps-in", type=float, default=120.0)
    p.add_argument("--fps-out", type=float, default=50.0)
    p.add_argument("--max-seconds", type=float, default=10.0)
    p.add_argument("--out", default="results/retarget")
    args = p.parse_args()
    clip = Path(args.amc).stem
    m, q_default = load_model()
    rt = Retargeter(m, q_default, IKConfig())

    skel, pos, rot, n_in = human_clip(args.asf, args.amc, args.fps_in, args.fps_out, args.max_seconds)
    pos, rot = canonicalize(pos, rot)
    K = len(KEYPOINTS)
    human_kp, human_toes = pos[:, :K], pos[:, K:]

    # Robot rest keypoints (segment lengths only) from the default keyframe.
    robot_rest = rt.keypoints(q_default)
    targets, ratios = scale_targets(human_kp, robot_rest, PARENTS, LEG_SEGMENTS)
    # Pelvis orientation: the CMU root frame differs from the G1 pelvis frame by
    # a constant rotation; estimate it on frame 0 from the hip axis and up vector.
    root_rot_targets = []
    for t in range(len(targets)):
        left = targets[t, 1] - targets[t, 4]
        up = rot[t][:, 2]  # CMU root y-axis (spine up) maps to world z under CMU_TO_ZUP
        x = np.cross(left, up)
        x /= np.linalg.norm(x)
        y = left - np.dot(left, up) * up
        y /= np.linalg.norm(y)
        z = np.cross(x, y)
        root_rot_targets.append(np.stack([x, y, z], 1))
    root_rot_targets = np.stack(root_rot_targets)
    foot_rots = np.stack([[level_frame_from_heading(human_toes[t, i] - human_kp[t, KEYPOINTS.index(kp)])
                           for i, kp in enumerate([("left_ankle_roll_link", "ltibia"), ("right_ankle_roll_link", "rtibia")])]
                          for t in range(len(targets))])

    t0 = time.time()
    qs = rt.run(targets, root_rot_targets, foot_rots, q_default)
    ik_s = time.time() - t0

    # Ground: one constant vertical shift so the lowest ankle over the clip sits
    # at the ankle height of the default standing keyframe.
    rt.keypoints(q_default)
    ankle_h0 = min(rt.d.xpos[f][2] for f in rt.foot_ids)
    ankles = []
    for q in qs:
        rt.keypoints(q)
        ankles.append(min(rt.d.xpos[f][2] for f in rt.foot_ids))
    dz = ankle_h0 - min(ankles)
    qs[:, 2] += dz
    targets[:, :, 2] += dz

    dt = 1.0 / args.fps_out
    metrics = retarget_metrics(m, qs, targets, rt, dt, ankle_h0)
    metrics.update({"clip": clip, "source": "CMU Graphics Lab Motion Capture Database, subject 02 trial 01 (walk)",
                    "input_frames_120hz": n_in, "segment_scale_ratios": {KEYPOINTS[k][0]: float(ratios[k]) for k in range(K)},
                    "ground_shift_m": float(dz), "ik_wall_s": ik_s, "ik_iters_per_frame": rt.cfg.iters,
                    "human_root_height_mean_m": float(human_kp[:, 0, 2].mean()),
                    "robot_root_height_mean_m": float(qs[:, 2].mean()),
                    "root_forward_distance_m": float(qs[-1, 0] - qs[0, 0])})
    qv = finite_diff_qvel(m, qs, dt)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{clip}_reference.npz", qpos=qs, qvel=qv, dt=dt, targets=targets,
                        human_keypoints=human_kp)
    (out / f"{clip}_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if not isinstance(v, dict)}, indent=1))


if __name__ == "__main__":
    main()

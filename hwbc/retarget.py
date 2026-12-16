"""Kinematic motion retargeting: human keypoints -> humanoid joint trajectory.

Pipeline per clip:
  1. Human joint positions from ASF/AMC FK (metres, Z-up), resampled to the
     control rate.
  2. Per-segment scaling: walk each kinematic chain (pelvis -> hip -> knee ->
     ankle, pelvis -> shoulder -> elbow -> wrist) and rebuild every child
     target as  t_child = t_parent + (L_robot / L_human) * (p_child - p_parent).
     Segment directions are kept; segment lengths become the robot's.
  3. Damped least-squares IK on the full floating-base model (MuJoCo CPU):
     position residuals at keypoints, orientation residuals for the pelvis and
     feet (feet are kept level, yaw from the human foot), and a weak posture
     prior. Joint limits are enforced by projection after every step
     (projected Gauss-Newton), so the output never leaves the joint ranges.
  4. A single per-clip vertical offset puts the lowest foot on the ground.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

# (robot body, human ASF bone whose distal end is the same anatomical joint)
KEYPOINTS: list[tuple[str, str]] = [
    ("pelvis", "root"),
    ("left_hip_roll_link", "lhipjoint"),
    ("left_knee_link", "lfemur"),
    ("left_ankle_roll_link", "ltibia"),
    ("right_hip_roll_link", "rhipjoint"),
    ("right_knee_link", "rfemur"),
    ("right_ankle_roll_link", "rtibia"),
    ("left_shoulder_roll_link", "lclavicle"),
    ("left_elbow_link", "lhumerus"),
    ("left_wrist_roll_link", "lradius"),
    ("right_shoulder_roll_link", "rclavicle"),
    ("right_elbow_link", "rhumerus"),
    ("right_wrist_roll_link", "rradius"),
]
# parent index of each keypoint in KEYPOINTS (-1 = root)
PARENTS = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11]
FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
HUMAN_TOES = ("lfoot", "rfoot")


LEG_SEGMENTS = (2, 3, 5, 6)  # thigh and shank segments, used for the root/stride scale


def scale_targets(human: np.ndarray, robot_rest: np.ndarray, parents: list[int],
                  root_ratio_idx: tuple[int, ...] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per-segment scaling of human keypoints onto robot segment lengths.

    human: (T, K, 3) human keypoints. robot_rest: (K, 3) robot keypoints in a
    reference pose (only segment lengths are used). Returns (targets, ratios)
    where ratios[k] = L_robot / L_human for the segment (parent(k), k).
    The root target is the human root scaled by the mean ratio over
    `root_ratio_idx` (default: all segments; pass LEG_SEGMENTS), so stride
    length and pelvis height shrink consistently.
    """
    T, K, _ = human.shape
    ratios = np.ones(K)
    for k, p in enumerate(parents):
        if p < 0:
            continue
        lh = np.linalg.norm(human[:, k] - human[:, p], axis=-1).mean()
        lr = np.linalg.norm(robot_rest[k] - robot_rest[p])
        ratios[k] = lr / max(lh, 1e-9)
    leg_idx = [k for k in (root_ratio_idx or range(1, K)) if parents[k] >= 0]
    leg_ratio = float(np.mean(ratios[leg_idx]))
    out = np.zeros_like(human)
    out[:, 0] = human[:, 0] * leg_ratio
    for k, p in enumerate(parents):
        if p < 0:
            continue
        out[:, k] = out[:, p] + ratios[k] * (human[:, k] - human[:, p])
    ratios[0] = leg_ratio
    return out, ratios


def rotvec_error(r_target: np.ndarray, r_current: np.ndarray) -> np.ndarray:
    """World-frame rotation vector e such that exp([e]) @ r_current = r_target."""
    r_err = r_target @ r_current.T
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, r_err.reshape(-1))
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def level_frame_from_heading(forward: np.ndarray) -> np.ndarray:
    """Rotation with z up and x along the horizontal projection of `forward`."""
    f = np.array([forward[0], forward[1], 0.0])
    n = np.linalg.norm(f)
    f = np.array([1.0, 0.0, 0.0]) if n < 1e-9 else f / n
    z = np.array([0.0, 0.0, 1.0])
    y = np.cross(z, f)
    return np.stack([f, y, z], axis=1)


@dataclass
class IKConfig:
    iters: int = 40
    damping: float = 1e-2
    w_pos: float = 1.0
    w_root_pos: float = 2.0
    w_root_rot: float = 0.5
    w_foot_rot: float = 0.3
    w_posture: float = 0.02
    w_smooth: float = 0.1
    # extra posture weight for joints that IK leaves weakly determined (twist axes)
    posture_extra: tuple[tuple[str, float], ...] = (("hip_yaw", 0.3), ("waist", 0.3), ("wrist", 0.3), ("shoulder_yaw", 0.1))
    step: float = 0.8


class Retargeter:
    def __init__(self, model: mujoco.MjModel, q_default: np.ndarray, cfg: IKConfig | None = None):
        self.m = model
        self.d = mujoco.MjData(model)
        self.cfg = cfg or IKConfig()
        self.q_default = q_default.copy()
        self.body_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) for b, _ in KEYPOINTS]
        if min(self.body_ids) < 0:
            missing = [b for (b, _), i in zip(KEYPOINTS, self.body_ids) if i < 0]
            raise ValueError(f"bodies missing from model: {missing}")
        self.foot_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in FOOT_BODIES]
        # hinge/slide joints after the free joint
        self.jnt_lo = model.jnt_range[1:, 0].copy()
        self.jnt_hi = model.jnt_range[1:, 1].copy()
        self.limited = model.jnt_limited[1:].astype(bool)
        names = [model.joint(i).name for i in range(1, model.njnt)]
        self.w_post = np.full(len(names), self.cfg.w_posture)
        for key, w in self.cfg.posture_extra:
            for i, n in enumerate(names):
                if key in n:
                    self.w_post[i] = max(self.w_post[i], w)

    def keypoints(self, q: np.ndarray) -> np.ndarray:
        self.d.qpos[:] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.xpos[self.body_ids].copy()

    def clamp(self, q: np.ndarray) -> np.ndarray:
        j = q[7:]
        j[self.limited] = np.clip(j[self.limited], self.jnt_lo[self.limited], self.jnt_hi[self.limited])
        return q

    def solve_frame(self, q0: np.ndarray, targets: np.ndarray, root_rot: np.ndarray, foot_rots: list[np.ndarray]) -> np.ndarray:
        m, d, c = self.m, self.d, self.cfg
        nv = m.nv
        q = q0.copy()
        jacp = np.zeros((3, nv))
        jacr = np.zeros((3, nv))
        for _ in range(c.iters):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            rows, res = [], []
            for k, bid in enumerate(self.body_ids):
                w = c.w_root_pos if k == 0 else c.w_pos
                mujoco.mj_jacBody(m, d, jacp, jacr, bid)
                rows.append(w * jacp.copy())
                res.append(w * (targets[k] - d.xpos[bid]))
            mujoco.mj_jacBody(m, d, jacp, jacr, self.body_ids[0])
            rows.append(c.w_root_rot * jacr.copy())
            res.append(c.w_root_rot * rotvec_error(root_rot, d.xmat[self.body_ids[0]].reshape(3, 3)))
            for fid, fr in zip(self.foot_ids, foot_rots):
                mujoco.mj_jacBody(m, d, jacp, jacr, fid)
                rows.append(c.w_foot_rot * jacr.copy())
                res.append(c.w_foot_rot * rotvec_error(fr, d.xmat[fid].reshape(3, 3)))
            # posture prior on actuated joints (tangent space = qpos for hinges)
            post = np.zeros((nv - 6, nv))
            post[:, 6:] = np.diag(self.w_post)
            rows.append(post)
            res.append(self.w_post * (self.q_default[7:] - q[7:]))
            # temporal smoothness: stay near the previous frame's solution, which
            # stops IK from jumping between branches (e.g. hip-yaw flips on a straight leg)
            if c.w_smooth > 0:
                sm = np.zeros((nv - 6, nv))
                sm[:, 6:] = np.eye(nv - 6) * c.w_smooth
                rows.append(sm)
                res.append(c.w_smooth * (q0[7:] - q[7:]))
            J = np.concatenate(rows, 0)
            r = np.concatenate(res, 0)
            dq = np.linalg.solve(J.T @ J + c.damping * np.eye(nv), J.T @ r)
            mujoco.mj_integratePos(m, q, c.step * dq, 1.0)
            q = self.clamp(q)
        return q

    def run(self, targets: np.ndarray, root_rots: np.ndarray, foot_rots: np.ndarray, q_init: np.ndarray) -> np.ndarray:
        T = targets.shape[0]
        qs = np.zeros((T, self.m.nq))
        q = q_init.copy()
        q[:3] = targets[0, 0]
        for t in range(T):
            # the first frame starts from the default pose, so give it extra passes
            for _ in range(5 if t == 0 else 1):
                q = self.solve_frame(q, targets[t], root_rots[t], [foot_rots[t, 0], foot_rots[t, 1]])
            qs[t] = q
        return qs


def finite_diff_qvel(model: mujoco.MjModel, qs: np.ndarray, dt: float) -> np.ndarray:
    T = qs.shape[0]
    v = np.zeros((T, model.nv))
    for t in range(T - 1):
        mujoco.mj_differentiatePos(model, v[t], dt, qs[t], qs[t + 1])
    v[-1] = v[-2]
    return v


def retarget_metrics(model: mujoco.MjModel, qs: np.ndarray, targets: np.ndarray, rt: Retargeter, dt: float, ground_h: float) -> dict:
    T = qs.shape[0]
    kp = np.stack([rt.keypoints(q) for q in qs])  # (T,K,3)
    err = np.linalg.norm(kp - targets, axis=-1)  # (T,K)
    per_kp = {KEYPOINTS[k][0]: float(err[:, k].mean()) for k in range(len(KEYPOINTS))}
    # segment direction agreement
    cos = []
    for k, p in enumerate(PARENTS):
        if p < 0:
            continue
        a = kp[:, k] - kp[:, p]
        b = targets[:, k] - targets[:, p]
        cos.append(np.sum(a * b, -1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-9))
    ang = np.degrees(np.arccos(np.clip(np.stack(cos, 1), -1, 1)))
    j = qs[:, 7:]
    lim = rt.limited
    viol = np.maximum(j[:, lim] - rt.jnt_hi[lim], 0) + np.maximum(rt.jnt_lo[lim] - j[:, lim], 0)
    # foot skate: horizontal speed of a foot while it is within 2 cm of its ground height
    feet = np.stack([[rt.d.xpos[f].copy() for f in rt.foot_ids] for q in qs for _ in [rt.keypoints(q)]])
    vel = np.linalg.norm(np.diff(feet[:, :, :2], axis=0), axis=-1) / dt
    contact = feet[:-1, :, 2] < ground_h + 0.02
    qv = finite_diff_qvel(model, qs, dt)
    return {
        "frames": int(T),
        "dt": dt,
        "keypoint_err_mean_m": float(err.mean()),
        "keypoint_err_p95_m": float(np.percentile(err, 95)),
        "keypoint_err_max_m": float(err.max()),
        "keypoint_err_mean_by_body_m": per_kp,
        "segment_dir_err_mean_deg": float(ang.mean()),
        "segment_dir_err_max_deg": float(ang.max()),
        "joint_limit_violation_max_rad": float(viol.max()) if viol.size else 0.0,
        "foot_skate_mean_mps": float(vel[contact].mean()) if contact.any() else 0.0,
        "foot_contact_fraction": float(contact.mean()),
        "joint_speed_max_radps": float(np.abs(qv[:, 6:]).max()),
        "joint_speed_p99_radps": float(np.percentile(np.abs(qv[:, 6:]), 99)),
    }

"""DeepMimic-style tracking reward terms (pure jax.numpy, usable on CPU or GPU).

Each term maps a tracking error to (0, 1] with exp(-scale * err), so the total
reward stays bounded and no single error term can dominate by going to -inf.
"""
from __future__ import annotations

import jax.numpy as jnp


def exp_kernel(sq_err, scale):
    return jnp.exp(-scale * sq_err)


def joint_pose_reward(q, q_ref, scale=2.0):
    """exp(-k * sum_j (q_j - q_ref_j)^2) over actuated joints."""
    return exp_kernel(jnp.sum(jnp.square(q - q_ref), axis=-1), scale)


def joint_vel_reward(qd, qd_ref, scale=0.01):
    return exp_kernel(jnp.sum(jnp.square(qd - qd_ref), axis=-1), scale)


def body_pos_reward(x, x_ref, scale=10.0):
    """x, x_ref: (..., K, 3) body positions (end effectors). Mean over K."""
    return exp_kernel(jnp.mean(jnp.sum(jnp.square(x - x_ref), axis=-1), axis=-1), scale)


def quat_angle(q1, q2):
    """Smallest rotation angle (rad) between unit quaternions (w, x, y, z)."""
    dot = jnp.abs(jnp.sum(q1 * q2, axis=-1))
    return 2.0 * jnp.arccos(jnp.clip(dot, 0.0, 1.0))


def root_reward(pos, pos_ref, quat, quat_ref, pos_scale=20.0, rot_scale=2.0):
    pos_err = jnp.sum(jnp.square(pos - pos_ref), axis=-1)
    rot_err = jnp.square(quat_angle(quat, quat_ref))
    return exp_kernel(pos_scale * pos_err + rot_scale * rot_err, 1.0)


DEFAULT_WEIGHTS = {"pose": 0.5, "vel": 0.1, "body": 0.2, "root": 0.2}


def deepmimic_reward(terms: dict, weights: dict | None = None):
    """Weighted sum of terms. Weights sum to 1 so the reward lies in (0, 1]."""
    w = weights or DEFAULT_WEIGHTS
    return sum(w[k] * terms[k] for k in w)


def velocity_tracking_error(v_xy, cmd_xy, yaw_rate, cmd_yaw):
    """Per-step absolute tracking errors used by the locomotion evaluation."""
    lin = jnp.linalg.norm(v_xy - cmd_xy, axis=-1)
    ang = jnp.abs(yaw_rate - cmd_yaw)
    return lin, ang

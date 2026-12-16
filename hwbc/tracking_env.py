"""MJX motion-tracking (imitation) environment for the Unitree G1.

DeepMimic-style setup:
  * reference state initialisation (RSI): each episode starts at a random
    frame of the retargeted clip, in the reference pose and velocity;
  * PD targets = reference joint angles of the next frame + scaled residual
    action, so the policy learns corrections around the reference;
  * reward = weighted sum of exp-kernel tracking terms (hwbc.rewards);
  * early termination when the root height drifts > 0.25 m from the
    reference, the torso tips over, or mean body-position error > 0.35 m.

The model is the mesh-free copy of the Playground G1 (same masses, joints,
actuators and collision geoms), so it loads without external assets.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from ml_collections import config_dict
from mujoco import mjx
from flax import struct

from hwbc import rewards
from hwbc.retarget import KEYPOINTS

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_XML = ROOT / "assets" / "g1" / "g1_nomesh.xml"
DEFAULT_REF = ROOT / "results" / "retarget" / "02_01_reference.npz"
TRACK_BODIES = [b for b, _ in KEYPOINTS[1:]]  # end effectors and mid joints (pelvis handled by root term)


def default_config() -> config_dict.ConfigDict:
    return config_dict.create(
        ctrl_dt=0.02,
        sim_dt=0.002,
        impl="jax",
        naconmax=8192,
        njmax=90,
        action_scale=0.25,
        rsi_max_start_frac=0.8,
        init_noise=0.02,
        max_root_height_err=0.25,
        max_body_err=0.35,
        weights=config_dict.create(pose=0.5, vel=0.1, body=0.2, root=0.2),
        scales=config_dict.create(pose=2.0, vel=0.01, body=10.0, root_pos=20.0, root_rot=2.0),
    )


def compute_reference_bodies(model: mujoco.MjModel, qpos: np.ndarray, bodies: list[str]) -> np.ndarray:
    d = mujoco.MjData(model)
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in bodies]
    out = np.zeros((qpos.shape[0], len(ids), 3))
    for t, q in enumerate(qpos):
        d.qpos[:] = q
        mujoco.mj_kinematics(model, d)
        out[t] = d.xpos[ids]
    return out


def quat_rotate_inv(q, v):
    """Rotate world vector v into the frame of unit quaternion q (w, x, y, z)."""
    w, xyz = q[0], q[1:]
    t = 2.0 * jp.cross(xyz, v)
    # inverse rotation uses the conjugate: v' = v - w*t + xyz x t with xyz negated
    return v - w * t + jp.cross(xyz, t)


@struct.dataclass
class State:
    """Same fields as the Playground/Brax env state, so their wrappers and PPO accept it."""

    data: mjx.Data
    obs: Any
    reward: jax.Array
    done: jax.Array
    metrics: dict
    info: dict


def make_data(model, qpos, qvel, ctrl, impl, naconmax, njmax):
    data = mjx.make_data(model, impl=impl, naconmax=naconmax, njmax=njmax)
    return data.replace(qpos=qpos, qvel=qvel, ctrl=ctrl)


def physics_step(model, data, ctrl, n_substeps):
    def body(d, _):
        return mjx.step(model, d.replace(ctrl=ctrl)), None

    return jax.lax.scan(body, data, (), n_substeps)[0]


class G1Tracking:
    def __init__(self, ref_path: str | Path = DEFAULT_REF, xml_path: str | Path = DEFAULT_XML,
                 config: config_dict.ConfigDict | None = None, ref: dict | None = None):
        self._config = (config or default_config()).lock()
        self._xml = str(xml_path)
        self._mj_model = mujoco.MjModel.from_xml_path(self._xml)
        self._mj_model.opt.timestep = self.sim_dt
        self._mjx_model = mjx.put_model(self._mj_model, impl=self._config.impl)
        if ref is None:
            ref = dict(np.load(ref_path))
        self._ref_q = jp.asarray(ref["qpos"], dtype=jp.float32)
        self._ref_qd = jp.asarray(ref["qvel"], dtype=jp.float32)
        self._T = int(ref["qpos"].shape[0])
        self._ref_x = jp.asarray(compute_reference_bodies(self._mj_model, np.asarray(ref["qpos"]), TRACK_BODIES),
                                 dtype=jp.float32)
        self._body_ids = np.array([mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, b) for b in TRACK_BODIES])
        self._pelvis = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self._torso = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self._default = jp.asarray(self._mj_model.keyframe("knees_bent").qpos[7:], dtype=jp.float32)
        self._nu = self._mj_model.nu

    # --- properties used by the Brax wrappers and PPO ---------------------------
    @property
    def dt(self) -> float:
        return self._config.ctrl_dt

    @property
    def sim_dt(self) -> float:
        return self._config.sim_dt

    @property
    def n_substeps(self) -> int:
        return int(round(self.dt / self.sim_dt))

    @property
    def observation_size(self):
        obs = jax.eval_shape(self.reset, jax.random.PRNGKey(0)).obs
        return jax.tree_util.tree_map(lambda x: x.shape, obs)

    @property
    def unwrapped(self):
        return self

    @property
    def xml_path(self) -> str:
        return self._xml

    @property
    def action_size(self) -> int:
        return self._nu

    @property
    def mj_model(self) -> mujoco.MjModel:
        return self._mj_model

    @property
    def mjx_model(self) -> mjx.Model:
        return self._mjx_model

    @property
    def clip_len(self) -> int:
        return self._T

    # --- env API ---------------------------------------------------------------
    def reset(self, rng: jax.Array) -> State:
        rng, k1, k2 = jax.random.split(rng, 3)
        t0 = jax.random.randint(k1, (), 0, max(1, int(self._T * self._config.rsi_max_start_frac)))
        qpos = self._ref_q[t0]
        noise = self._config.init_noise * jax.random.normal(k2, (self._nu,))
        qpos = qpos.at[7:].add(noise)
        qvel = self._ref_qd[t0]
        data = make_data(self._mj_model, qpos=qpos, qvel=qvel, ctrl=qpos[7:],
                                 impl=self._mjx_model.impl.value, naconmax=self._config.naconmax,
                                 njmax=self._config.njmax)
        data = mjx.forward(self._mjx_model, data)
        # The clip phase is stored in data.time, so Brax's cached-state auto-reset (which
        # restores data and obs but not info) keeps phase and physics state consistent.
        data = data.replace(time=t0.astype(data.time.dtype) * self.dt)
        info = {"rng": rng, "t": t0, "last_act": jp.zeros(self._nu)}
        metrics = {f"reward/{k}": jp.zeros(()) for k in ("pose", "vel", "body", "root")}
        metrics["body_err_m"] = jp.zeros(())
        obs = self._obs(data, info)
        return State(data, obs, jp.zeros(()), jp.zeros(()), metrics, info)

    def step(self, state: State, action: jax.Array) -> State:
        t = self.phase_index(state.data)
        t_next = jp.minimum(t + 1, self._T - 1)
        target = self._ref_q[t_next, 7:] + self._config.action_scale * action
        data = physics_step(self._mjx_model, state.data, target, self.n_substeps)
        terms, body_err = self.reward_terms(data, t_next)
        reward = rewards.deepmimic_reward(terms, dict(self._config.weights))
        root_h_err = jp.abs(data.qpos[2] - self._ref_q[t_next, 2])
        torso_up = data.xmat[self._torso][2, 2]
        fell = (root_h_err > self._config.max_root_height_err) | (torso_up < 0.3) | (body_err > self._config.max_body_err)
        fell = fell | jp.isnan(data.qpos).any()
        end = t_next >= self._T - 1
        done = fell | end
        reward = jp.where(fell, 0.0, reward)
        info = dict(state.info)
        info["t"] = t_next
        info["last_act"] = action
        metrics = dict(state.metrics)
        for k, v in terms.items():
            metrics[f"reward/{k}"] = v
        metrics["body_err_m"] = body_err
        obs = self._obs(data, info)
        return state.replace(data=data, obs=obs, reward=reward, done=done.astype(jp.float32),
                             metrics=metrics, info=info)

    # --- pieces (public so they can be unit-tested) ---------------------------
    def phase_index(self, data: mjx.Data) -> jax.Array:
        return jp.clip(jp.round(data.time / self.dt).astype(jp.int32), 0, self._T - 1)

    def reward_terms(self, data: mjx.Data, t: jax.Array) -> tuple[dict[str, jax.Array], jax.Array]:
        c = self._config.scales
        q, q_ref = data.qpos[7:], self._ref_q[t, 7:]
        qd, qd_ref = data.qvel[6:], self._ref_qd[t, 6:]
        x = data.xpos[self._body_ids]
        x_ref = self._ref_x[t]
        body_err = jp.mean(jp.linalg.norm(x - x_ref, axis=-1))
        terms = {
            "pose": rewards.joint_pose_reward(q, q_ref, c.pose),
            "vel": rewards.joint_vel_reward(qd, qd_ref, c.vel),
            "body": rewards.body_pos_reward(x, x_ref, c.body),
            "root": rewards.root_reward(data.qpos[:3], self._ref_q[t, :3], data.qpos[3:7], self._ref_q[t, 3:7],
                                        c.root_pos, c.root_rot),
        }
        return terms, body_err

    def _obs(self, data: mjx.Data, info: dict[str, Any]) -> dict[str, jax.Array]:
        t = self.phase_index(data)
        t_next = jp.minimum(t + 1, self._T - 1)
        quat = data.qpos[3:7]
        grav = quat_rotate_inv(quat, jp.array([0.0, 0.0, -1.0]))
        lin = quat_rotate_inv(quat, data.qvel[:3])
        # KNOWN ISSUE (kept so the committed tracking checkpoint stays valid):
        # MuJoCo's free-joint angular velocity qvel[3:6] is already in the body
        # frame, so this extra rotation is not the body angular velocity. It is
        # still a deterministic function of the state, so the policy can use it,
        # but a retrain should use data.qvel[3:6] directly.
        ang = quat_rotate_inv(quat, data.qvel[3:6])
        d_root = quat_rotate_inv(quat, self._ref_q[t_next, :3] - data.qpos[:3])
        phase = t.astype(jp.float32) / (self._T - 1)
        state = jp.concatenate([
            jp.array([data.qpos[2]]), grav, lin, ang,
            data.qpos[7:] - self._default, data.qvel[6:], info["last_act"],
            self._ref_q[t_next, 7:] - data.qpos[7:], d_root,
            jp.array([jp.sin(2 * jp.pi * phase), jp.cos(2 * jp.pi * phase)]),
        ])
        return {"state": state, "privileged_state": state}

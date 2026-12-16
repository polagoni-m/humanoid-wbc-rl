"""Sim-to-sim check: run an MJX-trained locomotion policy in classic MuJoCo (CPU).

The observation vector, PD targets, control rate (50 Hz), substeps and
initial-state distribution mirror the Playground G1 joystick env, but physics
is stepped by the C MuJoCo engine (mj_step) instead of MJX. The same seeded
commands as the MJX nominal evaluation are used (no pushes, no domain
randomization, no observation noise), so differences come from the simulator.

  python scripts/sim2sim.py --run runs/locomotion/full_dr --episodes 64
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco_playground import registry

from hwbc.ppo_runner import load_policy
from scripts.eval_locomotion import ENV, command_list, summarize


def sensor(m, d, name):
    i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, name)
    a, n = m.sensor_adr[i], m.sensor_dim[i]
    return d.sensordata[a:a + n].copy()


def quat_mul(a, b):
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, a, b)
    return out


class CpuG1:
    def __init__(self, env, cfg, seed):
        self.m = env.mj_model
        self.d = mujoco.MjData(self.m)
        self.n_sub = int(env.n_substeps)
        self.dt = env.dt
        self.default = self.m.keyframe("knees_bent").qpos[7:].copy()
        self.init_q = self.m.keyframe("knees_bent").qpos.copy()
        self.action_scale = cfg.action_scale
        self.imu = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "imu_in_pelvis")
        if self.imu < 0:
            self.imu = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "imu")
        self.rng = np.random.default_rng(seed)
        torso = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "imu_in_torso")
        self.torso_site = torso

    def reset(self, cmd):
        r = self.rng
        q = self.init_q.copy()
        q[0:2] += r.uniform(-0.5, 0.5, 2)
        yaw = r.uniform(-3.14, 3.14)
        q[3:7] = quat_mul(q[3:7], np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]))
        q[7:] = q[7:] * r.uniform(0.5, 1.5, q[7:].shape)
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[:] = q
        self.d.qvel[:6] = r.uniform(-0.5, 0.5, 6)
        self.d.ctrl[:] = q[7:]
        mujoco.mj_forward(self.m, self.d)
        freq = r.uniform(1.25, 1.5)
        self.phase_dt = 2 * np.pi * self.dt * freq
        self.phase = np.array([0.0, np.pi])
        self.last_act = np.zeros(self.m.nu)
        self.cmd = np.asarray(cmd, dtype=np.float64)
        return self.obs()

    def obs(self):
        m, d = self.m, self.d
        linvel = sensor(m, d, "local_linvel_pelvis")
        gyro = sensor(m, d, "gyro_pelvis")
        gravity = d.site_xmat[self.imu].reshape(3, 3).T @ np.array([0, 0, -1.0])
        ph = np.concatenate([np.cos(self.phase), np.sin(self.phase)])
        state = np.concatenate([linvel, gyro, gravity, self.cmd, d.qpos[7:] - self.default, d.qvel[6:],
                                self.last_act, ph]).astype(np.float32)
        return state

    def fallen(self):
        """Same termination rule as the MJX env: torso tipped past horizontal,
        or foot-foot / foot-shin contact."""
        m, d = self.m, self.d
        if sensor(m, d, "upvector_torso")[-1] < 0.0:
            return True
        for s in ("right_foot_left_foot_found", "left_foot_right_shin_found", "right_foot_left_shin_found"):
            if sensor(m, d, s)[0] > 0:
                return True
        return False

    def step(self, action):
        self.d.ctrl[:] = self.default + action * self.action_scale
        for _ in range(self.n_sub):
            mujoco.mj_step(self.m, self.d)
        # Playground's G1 step() builds the observation BEFORE it updates
        # info["last_act"] and info["phase"], so the obs after step t carries
        # a_{t-1} and the pre-increment phase. Mirror that order exactly.
        obs = self.obs()
        self.last_act = np.asarray(action, dtype=np.float64)
        p = self.phase + self.phase_dt
        self.phase = np.fmod(p + np.pi, 2 * np.pi) - np.pi
        return obs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--episodes", type=int, default=64)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--out", default="results/sim2sim")
    args = p.parse_args()
    run = Path(args.run)
    meta = json.loads((run / "meta.json").read_text())
    cfg = registry.get_default_config(ENV)
    cfg.noise_config.level = 0.0
    cfg.push_config.enable = False
    cfg.impl = "jax"  # only used to build the mj_model; physics below is mj_step
    env = registry.load(ENV, config=cfg)
    policy = load_policy(run / "params.pkl", env.observation_size, env.action_size, meta["network"])
    pol = jax.jit(lambda o, k: policy(o, k)[0], backend="cpu")
    cmds = command_list(args.episodes, args.seed, cfg)  # first N of the MJX eval's 256 commands
    sim = CpuG1(env, cfg, args.seed)
    priv_dim = env.observation_size["privileged_state"][0]
    settle = int(1.0 / sim.dt)
    rows = []
    key = jax.random.PRNGKey(0)
    for i in range(args.episodes):
        o = sim.reset(cmds[i])
        fall_step, lin_sum, yaw_sum, cnt = args.steps, 0.0, 0.0, 0
        for t in range(args.steps):
            obs = {"state": jnp.asarray(o), "privileged_state": jnp.zeros(priv_dim)}
            a = np.asarray(pol(obs, key))
            o = sim.step(a)
            if sim.fallen() or not np.isfinite(sim.d.qpos).all():
                fall_step = t
                break
            if t >= settle:
                v = sensor(sim.m, sim.d, "local_linvel_pelvis")
                w = sensor(sim.m, sim.d, "gyro_pelvis")
                lin_sum += float(np.linalg.norm(v[:2] - cmds[i, :2]))
                yaw_sum += float(abs(w[2] - cmds[i, 2]))
                cnt += 1
        nan = float("nan")
        rows.append({"episode": i, "cmd_vx": float(cmds[i, 0]), "cmd_vy": float(cmds[i, 1]),
                     "cmd_yaw": float(cmds[i, 2]), "fell": fall_step < args.steps, "fall_step": fall_step,
                     "lin_vel_err_mps": lin_sum / cnt if cnt else nan,
                     "yaw_rate_err_radps": yaw_sum / cnt if cnt else nan})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"cpu_mujoco_{run.name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    s = summarize(rows, args.steps, sim.dt)
    s.update({"simulator": "mujoco-cpu (mj_step)", "policy": run.name, "seed": args.seed})
    (out / f"cpu_mujoco_{run.name}.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s))


if __name__ == "__main__":
    main()

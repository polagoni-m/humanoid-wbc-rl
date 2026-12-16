"""Render short GIFs (kept well under 5 MB).

  python -m scripts.render_gif reference   # retargeted CMU clip, kinematic playback
  python -m scripts.render_gif tracking    # MJX tracking-policy rollout (episode 0 of the eval)
  python -m scripts.render_gif locomotion --run runs/locomotion/full_dr --vx 0.8
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np


def g1_model():
    from mujoco_playground import registry

    env = registry.load("G1JoystickFlatTerrain")
    return env, env.mj_model


def render_qpos(m, qs, path, fps=25, stride=2, width=360, height=270):
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, height=height, width=width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    cam.distance, cam.elevation, cam.azimuth = 2.6, -15, 135
    frames = []
    for q in qs[::stride]:
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        r.update_scene(d, camera=cam)
        frames.append(r.render())
    imageio.mimsave(path, frames, duration=1000 / fps, loop=0)
    print("wrote", path, Path(path).stat().st_size // 1024, "KiB")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["reference", "tracking", "locomotion"])
    p.add_argument("--run", default="runs/locomotion/full_dr")
    p.add_argument("--vx", type=float, default=0.8)
    p.add_argument("--seconds", type=float, default=6.0)
    p.add_argument("--out", default="results/media")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env, m = g1_model()
    if args.what == "reference":
        qs = np.load("results/retarget/02_01_reference.npz")["qpos"]
        render_qpos(m, qs, out / "retarget_02_01_reference.gif")
    elif args.what == "tracking":
        qs = np.load("results/tracking/episode0_qpos.npy")
        render_qpos(m, qs, out / "tracking_02_01_policy.gif")
    else:
        import jax
        import jax.numpy as jnp

        from hwbc.ppo_runner import load_policy
        from scripts.sim2sim import CpuG1

        cfg = env._config
        run = Path(args.run)
        meta = json.loads((run / "meta.json").read_text())
        policy = load_policy(run / "params.pkl", env.observation_size, env.action_size, meta["network"])
        pol = jax.jit(lambda o, k: policy(o, k)[0], backend="cpu")
        sim = CpuG1(env, cfg, seed=0)
        o = sim.reset([args.vx, 0.0, 0.0])
        sim.d.qpos[3:7] = [1, 0, 0, 0]  # face +x for a clean view
        priv = env.observation_size["privileged_state"][0]
        qs = []
        for _ in range(int(args.seconds / sim.dt)):
            a = np.asarray(pol({"state": jnp.asarray(o), "privileged_state": jnp.zeros(priv)}, jax.random.PRNGKey(0)))
            o = sim.step(a)
            qs.append(sim.d.qpos.copy())
        render_qpos(m, np.array(qs), out / f"locomotion_{run.name}_cpu_vx{args.vx:g}.gif")


if __name__ == "__main__":
    main()

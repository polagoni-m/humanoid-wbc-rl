"""Train a DeepMimic-style tracking policy on the retargeted CMU walk clip, then evaluate it.

  python -m scripts.train_tracking --timesteps 40000000
  python -m scripts.train_tracking --eval-only

Evaluation: N seeded episodes that all start at frame 0 (no RSI) with small
joint noise; reports the fraction of the clip completed before early
termination, and mean body-position / joint-angle / root-position errors.
"""
from __future__ import annotations

import argparse
import functools
import json
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
from mujoco_playground import wrapper

from hwbc.ppo_runner import load_policy, run_ppo
from hwbc.tracking_env import G1Tracking, default_config

PPO = dict(
    num_timesteps=40_000_000, num_envs=4096, episode_length=1000, unroll_length=20, batch_size=256,
    num_minibatches=32, num_updates_per_batch=4, discounting=0.97, learning_rate=3e-4, entropy_cost=0.005,
    normalize_observations=True, reward_scaling=1.0, clipping_epsilon=0.2, max_grad_norm=1.0, action_repeat=1,
    network_factory=dict(policy_hidden_layer_sizes=(512, 256, 128), value_hidden_layer_sizes=(512, 256, 128),
                         policy_obs_key="state", value_obs_key="privileged_state"),
)


def evaluate(run: Path, episodes: int, seed: int, impl: str):
    cfg = default_config()
    cfg.impl = impl
    cfg.rsi_max_start_frac = 0.0  # always start at frame 0
    env = G1Tracking(config=cfg)
    meta = json.loads((run / "meta.json").read_text())
    policy = load_policy(run / "params.pkl", env.observation_size, env.action_size, meta["network"])
    reset = jax.jit(jax.vmap(env.reset))
    step = jax.jit(jax.vmap(env.step))
    act = jax.jit(jax.vmap(lambda o, k: policy(o, k)[0]))
    s = reset(jax.random.split(jax.random.PRNGKey(seed), episodes))
    T = env.clip_len
    alive = np.ones(episodes, bool)
    frames = np.zeros(episodes, int)
    body, joint, root = [], [], []
    qs = []
    key = jax.random.PRNGKey(seed + 1)
    for t in range(T - 1):
        key, sub = jax.random.split(key)
        s = step(s, act(s.obs, jax.random.split(sub, episodes)))
        tt = np.asarray(s.info["t"])
        ref_q = np.asarray(env._ref_q)[tt]
        q = np.asarray(s.data.qpos)
        fell = np.asarray(s.done).astype(bool) & (tt < T - 1)
        live_now = alive & ~fell
        if live_now.any():
            body.append(np.asarray(s.metrics["body_err_m"])[live_now])
            joint.append(np.abs(q[live_now, 7:] - ref_q[live_now, 7:]).mean(1))
            root.append(np.linalg.norm(q[live_now, :3] - ref_q[live_now, :3], axis=1))
        frames += live_now
        alive = live_now
        qs.append(q[0])
    cat = lambda xs: np.concatenate(xs) if xs else np.array([np.nan])  # noqa: E731
    res = {
        "episodes": episodes, "clip_frames": T, "seed": seed, "start_frame": 0,
        "completed_clip_rate": float(alive.mean()),
        "mean_fraction_of_clip_tracked": float((frames / (T - 1)).mean()),
        "body_pos_err_mean_m": float(cat(body).mean()),
        "joint_angle_err_mean_rad": float(cat(joint).mean()),
        "root_pos_err_mean_m": float(cat(root).mean()),
    }
    return res, np.stack(qs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--timesteps", type=int, default=40_000_000)
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--impl", default="warp")
    p.add_argument("--run", default="runs/tracking/walk_02_01")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--episodes", type=int, default=128)
    args = p.parse_args()
    run = Path(args.run)
    if not args.eval_only:
        cfg = default_config()
        cfg.impl = args.impl
        env = G1Tracking(config=cfg)
        params = dict(PPO)
        params["num_timesteps"] = args.timesteps
        params["num_envs"] = args.num_envs
        wrap = wrapper.wrap_for_brax_training
        run_ppo(env, params, run, seed=args.seed, wrap_env_fn=wrap,
                metrics_every=1_000_000, num_snapshots=10,
                extra_meta={"env": "G1Tracking", "clip": "02_01", "impl": args.impl, "env_config": cfg.to_dict()})
    res, q0 = evaluate(run, args.episodes, 2024, args.impl)
    out = Path("results/tracking")
    out.mkdir(parents=True, exist_ok=True)
    (out / "tracking_eval.json").write_text(json.dumps(res, indent=2))
    np.save(out / "episode0_qpos.npy", q0.astype(np.float32))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

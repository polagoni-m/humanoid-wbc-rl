"""Seeded evaluation of a velocity-command locomotion policy in MJX.

N episodes run in parallel, each with one fixed velocity command (held for
the whole episode). Two test conditions:
  nominal   : no domain randomization, no pushes
  perturbed : domain randomization (friction, masses, ...) + random pushes
Observation noise is off in both, so numbers isolate dynamics effects.

Per episode we record: fell (terminated before the end), mean |v_xy - cmd_xy|
and mean |yaw_rate - cmd_yaw| over steps after a 1 s settle while upright.

  python scripts/eval_locomotion.py --run runs/locomotion/full_dr --episodes 256
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from mujoco_playground import registry, wrapper

from hwbc.ppo_runner import load_policy

ENV = "G1JoystickFlatTerrain"


def sample_commands(n, seed, cfg):
    """Seeded command list. Note: each column is drawn as one block of n values,
    so sample_commands(64) is NOT the first 64 rows of sample_commands(256).
    Use command_list() to get a prefix of a longer list."""
    rng = np.random.default_rng(seed)
    c = np.stack([rng.uniform(*cfg.lin_vel_x, n), rng.uniform(*cfg.lin_vel_y, n),
                  rng.uniform(*cfg.ang_vel_yaw, n)], 1)
    return c.astype(np.float32)


def command_list(n, seed, cfg, pool=256):
    """The first n commands of the seeded `pool`-sized list used by the main evaluation."""
    return sample_commands(max(n, pool), seed, cfg)[:n]


def make_env(condition: str, impl: str, episode_steps: int):
    cfg = registry.get_default_config(ENV)
    cfg.impl = impl
    cfg.noise_config.level = 0.0
    cfg.push_config.enable = condition == "perturbed"
    env = registry.load(ENV, config=cfg)
    rand = registry.get_domain_randomizer(ENV) if condition == "perturbed" else None
    return env, cfg, rand


def evaluate(run_dir: Path, condition: str, episodes: int, seed: int, episode_steps: int, impl: str):
    meta = json.loads((run_dir / "meta.json").read_text())
    env, cfg, rand = make_env(condition, impl, episode_steps)
    if rand is not None:
        keys = jax.random.split(jax.random.PRNGKey(seed + 777), episodes)
        rand_fn = lambda m: rand(m, keys)  # noqa: E731
    else:
        rand_fn = None
    wenv = wrapper.wrap_for_brax_training(env, episode_length=episode_steps, randomization_fn=rand_fn)
    policy = load_policy(run_dir / "params.pkl", env.observation_size, env.action_size, meta["network"])
    cmds = jnp.asarray(command_list(episodes, seed, cfg))

    reset = jax.jit(wenv.reset)
    step = jax.jit(wenv.step)
    act_fn = jax.jit(jax.vmap(lambda o, k: policy(o, k)[0]))

    state = reset(jax.random.split(jax.random.PRNGKey(seed), episodes))
    state.info["command"] = cmds
    state = state.replace(obs=_obs_with_cmd(env, state, cmds))
    alive = jnp.ones(episodes, bool)
    settle = int(1.0 / env.dt)
    lin_err_sum = jnp.zeros(episodes)
    yaw_err_sum = jnp.zeros(episodes)
    count = jnp.zeros(episodes)
    fall_step = jnp.full(episodes, episode_steps)
    key = jax.random.PRNGKey(seed + 1)
    for t in range(episode_steps):
        key, sub = jax.random.split(key)
        a = act_fn(state.obs, jax.random.split(sub, episodes))
        state = step(state, a)
        state.info["command"] = cmds  # hold command fixed (env resamples after 500 steps)
        done = state.done.astype(bool) & alive
        fall_step = jnp.where(done & (state.info["truncation"] == 0), t, fall_step)
        alive = alive & ~(state.done.astype(bool) & (state.info["truncation"] == 0))
        if t >= settle:
            v = jax.vmap(lambda d: env.get_local_linvel(d, "pelvis"))(state.data)
            w = jax.vmap(lambda d: env.get_gyro(d, "pelvis"))(state.data)
            le = jnp.linalg.norm(v[:, :2] - cmds[:, :2], axis=-1)
            ye = jnp.abs(w[:, 2] - cmds[:, 2])
            m = alive.astype(jnp.float32)
            lin_err_sum += le * m
            yaw_err_sum += ye * m
            count += m
    fell = np.asarray(fall_step < episode_steps)
    cnt = np.asarray(count)
    per_ep = []
    for i in range(episodes):
        # Episodes that fell before the settle window ends have no error samples:
        # record NaN (not 0), so they are left out of the error means.
        lin = float(np.asarray(lin_err_sum)[i] / cnt[i]) if cnt[i] > 0 else float("nan")
        yaw = float(np.asarray(yaw_err_sum)[i] / cnt[i]) if cnt[i] > 0 else float("nan")
        per_ep.append({"episode": i, "cmd_vx": float(cmds[i, 0]), "cmd_vy": float(cmds[i, 1]),
                       "cmd_yaw": float(cmds[i, 2]), "fell": bool(fell[i]), "fall_step": int(fall_step[i]),
                       "lin_vel_err_mps": lin, "yaw_rate_err_radps": yaw})
    return per_ep, env.dt


def _obs_with_cmd(env, state, cmds):
    # Rebuild observation so the first action already sees the fixed command.
    obs = dict(state.obs)
    s = obs["state"]
    s = s.at[:, 9:12].set(cmds)
    obs["state"] = s
    p = obs["privileged_state"]
    obs["privileged_state"] = p.at[:, 9:12].set(cmds)
    return obs


def summarize(per_ep, episode_steps, dt):
    """Fall rate over all episodes; velocity errors over episodes that have at
    least one upright step after the settle window (NaN entries are skipped)."""
    fell = np.array([e["fell"] for e in per_ep], dtype=bool)
    lin = np.array([e["lin_vel_err_mps"] for e in per_ep], dtype=float)
    yaw = np.array([e["yaw_rate_err_radps"] for e in per_ep], dtype=float)
    ok = np.isfinite(lin) & np.isfinite(yaw)
    return {"episodes": len(per_ep), "episode_s": episode_steps * dt, "fall_rate": float(fell.mean()),
            "episodes_with_error_samples": int(ok.sum()),
            "lin_vel_err_mean_mps": float(lin[ok].mean()), "lin_vel_err_median_mps": float(np.median(lin[ok])),
            "yaw_rate_err_mean_radps": float(yaw[ok].mean()), "yaw_rate_err_median_radps": float(np.median(yaw[ok]))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--episodes", type=int, default=256)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--impl", default="warp")
    p.add_argument("--out", default="results/locomotion")
    args = p.parse_args()
    run = Path(args.run)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for cond in ("nominal", "perturbed"):
        per_ep, dt = evaluate(run, cond, args.episodes, args.seed, args.steps, args.impl)
        with open(out / f"eval_{run.name}_{cond}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(per_ep[0].keys()))
            w.writeheader()
            w.writerows(per_ep)
        summary[cond] = summarize(per_ep, args.steps, dt)
        print(run.name, cond, summary[cond], flush=True)
    summary["policy"] = run.name
    summary["seed"] = args.seed
    (out / f"eval_{run.name}.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

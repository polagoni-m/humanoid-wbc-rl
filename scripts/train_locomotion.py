"""Velocity-command locomotion for the Unitree G1 (29 DoF) with PPO on MJX.

Uses MuJoCo Playground's G1JoystickFlatTerrain task (reward, observations,
termination) and Brax PPO. Domain randomization (friction, joint friction,
armature, link masses, torso payload, joint offsets) and push perturbations
can be switched off for the ablation.

  python scripts/train_locomotion.py --tag full_dr --timesteps 60000000
  python scripts/train_locomotion.py --tag no_dr --no-dr --no-push --timesteps 60000000
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from mujoco_playground import registry, wrapper
from mujoco_playground.config import locomotion_params

from hwbc.ppo_runner import run_ppo

ENV = "G1JoystickFlatTerrain"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--timesteps", type=int, default=60_000_000)
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-dr", action="store_true")
    p.add_argument("--no-push", action="store_true")
    p.add_argument("--impl", default="warp")
    p.add_argument("--metrics-every", type=int, default=2_000_000)
    p.add_argument("--snapshots", type=int, default=10)
    p.add_argument("--out-root", default="runs/locomotion")
    args = p.parse_args()

    cfg = registry.get_default_config(ENV)
    cfg.impl = args.impl
    cfg.push_config.enable = not args.no_push
    env = registry.load(ENV, config=cfg)

    ppo_params = locomotion_params.brax_ppo_config(ENV).to_dict()
    ppo_params["num_timesteps"] = args.timesteps
    ppo_params["num_envs"] = args.num_envs
    randomizer = None if args.no_dr else registry.get_domain_randomizer(ENV)

    out = Path(args.out_root) / args.tag
    meta = {"env": ENV, "impl": args.impl, "domain_randomization": not args.no_dr,
            "push_perturbations": not args.no_push, "num_envs": args.num_envs,
            "env_config": json.loads(cfg.to_json())}
    run_ppo(env, ppo_params, out, seed=args.seed, randomization_fn=randomizer,
            wrap_env_fn=wrapper.wrap_for_brax_training, metrics_every=args.metrics_every,
            num_snapshots=args.snapshots, extra_meta=meta)
    print("saved", out)


if __name__ == "__main__":
    main()

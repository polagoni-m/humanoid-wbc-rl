"""PPO wall-clock scaling vs number of parallel MJX environments.

Each run trains G1JoystickFlatTerrain (domain randomization + pushes on) with
the same PPO hyper-parameters except num_envs, and logs the mean training
episode return every --metrics-every env steps with wall-clock time since the
process started (JIT compile included). Runs are stopped externally by a
fixed wall-clock budget (`timeout`), so every configuration gets the same time.
Time-to-threshold is computed afterwards by scripts/analyze_scaling.py.

  timeout 360 python -m scripts.scaling_ppo --num-envs 2048 --seed 0
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

from mujoco_playground import registry, wrapper
from mujoco_playground.config import locomotion_params

from hwbc.ppo_runner import run_ppo

ENV = "G1JoystickFlatTerrain"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num-envs", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--metrics-every", type=int, default=500_000)
    p.add_argument("--out-root", default="results/scaling/ppo")
    args = p.parse_args()
    cfg = registry.get_default_config(ENV)
    cfg.impl = "warp"
    env = registry.load(ENV, config=cfg)
    ppo_params = locomotion_params.brax_ppo_config(ENV).to_dict()
    ppo_params["num_envs"] = args.num_envs
    ppo_params["num_timesteps"] = 2_000_000_000  # never reached; the wall-clock budget stops the run
    out = Path(args.out_root) / f"n{args.num_envs}_s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    # GPU memory: nvidia-smi peak (whole GPU, minus the pre-start baseline) and
    # XLA allocator peak, rewritten every 5 s because the run is stopped by timeout.
    from scripts.scaling_throughput import GpuSampler, gpu_used_mib
    import jax
    baseline = gpu_used_mib()
    sampler = GpuSampler()
    sampler.start()

    def dump():
        while True:
            stats = jax.devices()[0].memory_stats() or {}
            (out / "gpu_mem.json").write_text(json.dumps({
                "nvsmi_baseline_mib": baseline, "nvsmi_peak_mib": sampler.peak,
                "nvsmi_delta_mib": sampler.peak - baseline,
                "xla_peak_bytes_in_use": int(stats.get("peak_bytes_in_use", -1))}))
            time.sleep(5)

    threading.Thread(target=dump, daemon=True).start()
    run_ppo(env, ppo_params, out, seed=args.seed, randomization_fn=registry.get_domain_randomizer(ENV),
            wrap_env_fn=wrapper.wrap_for_brax_training, metrics_every=args.metrics_every,
            num_snapshots=1000, extra_meta={"num_envs": args.num_envs})


if __name__ == "__main__":
    main()

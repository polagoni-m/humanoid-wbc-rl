"""Raw env-stepping throughput of the G1 joystick env: MJX (GPU) vs MuJoCo (CPU).

One configuration per process, so GPU memory numbers are not polluted by
earlier configurations. Run with XLA_PYTHON_CLIENT_PREALLOCATE=false so the
XLA allocator only holds what it needs.

  python scripts/scaling_throughput.py gpu --num-envs 2048 --repeat 0 --out results/scaling/throughput
  python scripts/scaling_throughput.py cpu --workers 1 --repeat 0 --out results/scaling/throughput
"""
from __future__ import annotations

import argparse
import json
import shutil
import os
import subprocess
import threading
import time
from pathlib import Path


def gpu_used_mib() -> float:
    try:
        exe = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
        out = subprocess.run([exe, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return float(out.strip().splitlines()[0])
    except Exception:
        return float("nan")


class GpuSampler(threading.Thread):
    def __init__(self, period=0.25):
        super().__init__(daemon=True)
        self.period, self.peak, self._halt = period, 0.0, threading.Event()

    def run(self):
        while not self._halt.is_set():
            v = gpu_used_mib()
            if v == v:
                self.peak = max(self.peak, v)
            time.sleep(self.period)

    def stop(self):
        self._halt.set()
        self.join()


def run_gpu(args) -> dict:
    baseline = gpu_used_mib()
    sampler = GpuSampler()
    sampler.start()
    import jax
    import jax.numpy as jnp
    from mujoco_playground import registry

    cfg = registry.get_default_config("G1JoystickFlatTerrain")
    cfg.impl = args.impl
    env = registry.load("G1JoystickFlatTerrain", config=cfg)
    n = args.num_envs
    reset = jax.jit(jax.vmap(env.reset))
    step = jax.jit(jax.vmap(env.step))
    key = jax.random.PRNGKey(args.repeat)
    t0 = time.time()
    s = reset(jax.random.split(key, n))
    act = 0.3 * jax.random.normal(key, (n, env.action_size))
    s = step(s, act)
    jax.block_until_ready(s.obs)
    compile_s = time.time() - t0
    # warm-up then timed loop
    for _ in range(5):
        s = step(s, act)
    jax.block_until_ready(s.obs)
    t0 = time.time()
    for _ in range(args.steps):
        s = step(s, act)
    jax.block_until_ready(s.obs)
    wall = time.time() - t0
    sampler.stop()
    stats = jax.devices()[0].memory_stats() or {}
    return {
        "backend": f"mjx-{args.impl}-gpu",
        "device": str(jax.devices()[0].device_kind),
        "num_envs": n,
        "repeat": args.repeat,
        "steps_per_env": args.steps,
        "wall_s": wall,
        "compile_s": compile_s,
        "env_steps_per_s": n * args.steps / wall,
        "physics_steps_per_s": n * args.steps * env.n_substeps / wall,
        "n_substeps": int(env.n_substeps),
        "xla_peak_bytes_in_use": int(stats.get("peak_bytes_in_use", -1)),
        "nvsmi_baseline_mib": baseline,
        "nvsmi_peak_mib": sampler.peak,
        "nvsmi_delta_mib": sampler.peak - baseline,
    }


def _cpu_worker(args_tuple):
    xml_path, assets_dir, steps, seed = args_tuple
    import mujoco
    import numpy as np
    from mujoco_playground import registry

    env = registry.load("G1JoystickFlatTerrain")
    m = env.mj_model
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    rng = np.random.default_rng(seed)
    n_sub = int(env.n_substeps)
    default = m.keyframe("knees_bent").qpos[7:].copy()
    t0 = time.time()
    for i in range(steps):
        d.ctrl[:] = default + 0.15 * rng.standard_normal(m.nu)
        for _ in range(n_sub):
            mujoco.mj_step(m, d)
        if d.qpos[2] < 0.3:
            mujoco.mj_resetDataKeyframe(m, d, 0)
    return steps, time.time() - t0


def run_cpu(args) -> dict:
    import multiprocessing as mp

    jobs = [(None, None, args.steps, 1000 * args.repeat + w) for w in range(args.workers)]
    t0 = time.time()
    if args.workers == 1:
        res = [_cpu_worker(jobs[0])]
    else:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            res = pool.map(_cpu_worker, jobs)
    total_steps = sum(r[0] for r in res)
    per_worker_wall = max(r[1] for r in res)
    return {
        "backend": "mujoco-cpu",
        "workers": args.workers,
        "cpu_count": os.cpu_count(),
        "repeat": args.repeat,
        "steps_per_worker": args.steps,
        "wall_s_including_spawn": time.time() - t0,
        "wall_s_stepping": per_worker_wall,
        "env_steps_per_s": total_steps / per_worker_wall,
        "physics_steps_per_s": total_steps * 10 / per_worker_wall,
        "n_substeps": 10,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["gpu", "cpu"])
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--impl", default="warp")
    p.add_argument("--repeat", type=int, default=0)
    p.add_argument("--out", default="results/scaling/throughput")
    args = p.parse_args()
    res = run_gpu(args) if args.mode == "gpu" else run_cpu(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"gpu_{args.impl}_n{args.num_envs}" if args.mode == "gpu" else f"cpu_w{args.workers}"
    (out / f"{tag}_r{args.repeat}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res))


if __name__ == "__main__":
    main()

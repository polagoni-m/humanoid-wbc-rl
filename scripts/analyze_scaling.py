"""Aggregate the scaling study into results/scaling/summary.json and plots.

Throughput: results/scaling/throughput/*.json (one file per config x repeat).
PPO: results/scaling/ppo/n<envs>_s<seed>/curve.jsonl (+ gpu_mem.json).
The reward threshold for "wall-clock to threshold" is passed explicitly and
recorded in the summary.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def load_throughput(root: Path):
    groups = defaultdict(list)
    for f in sorted(root.glob("*.json")):
        d = json.loads(f.read_text())
        if d["backend"] == "mujoco-cpu":
            key = ("mujoco-cpu", d["workers"])
        else:
            key = (d["backend"], d["num_envs"])
        groups[key].append(d)
    rows = []
    for (backend, n), ds in sorted(groups.items()):
        sps = [d["env_steps_per_s"] for d in ds]
        row = {"backend": backend, "parallel": n, "repeats": len(ds), "env_steps_per_s_mean": float(np.mean(sps)),
               "env_steps_per_s_min": float(np.min(sps)), "env_steps_per_s_max": float(np.max(sps))}
        if backend != "mujoco-cpu":
            mem = [d.get("nvsmi_delta_mib") for d in ds if d.get("nvsmi_delta_mib") == d.get("nvsmi_delta_mib")]
            row["gpu_mem_nvsmi_delta_mib_max"] = float(max(mem)) if mem else None
            row["xla_peak_mib_max"] = float(max(d["xla_peak_bytes_in_use"] for d in ds) / 2**20)
            row["compile_s_mean"] = float(np.mean([d["compile_s"] for d in ds]))
        rows.append(row)
    return rows


def load_ppo(root: Path, threshold: float):
    rows = []
    for d in sorted(root.glob("n*_s*")):
        m = re.match(r"n(\d+)_s(\d+)", d.name)
        n, s = int(m.group(1)), int(m.group(2))
        curve = [json.loads(ln) for ln in (d / "curve.jsonl").read_text().splitlines() if ln.strip()]
        mem = json.loads((d / "gpu_mem.json").read_text()) if (d / "gpu_mem.json").exists() else {}
        t_hit = next((c["wall_s"] for c in curve if c["episode/sum_reward"] >= threshold), None)
        s_hit = next((c["env_steps"] for c in curve if c["episode/sum_reward"] >= threshold), None)
        rows.append({"num_envs": n, "seed": s, "points": len(curve),
                     "first_log_wall_s": curve[0]["wall_s"] if curve else None,
                     "last_wall_s": curve[-1]["wall_s"] if curve else None,
                     "env_steps_at_end": curve[-1]["env_steps"] if curve else 0,
                     "train_env_steps_per_s": ((curve[-1]["env_steps"] - curve[0]["env_steps"]) /
                                               max(curve[-1]["wall_s"] - curve[0]["wall_s"], 1e-9)) if len(curve) > 1 else None,
                     "best_return": max((c["episode/sum_reward"] for c in curve), default=None),
                     "wall_s_to_threshold": t_hit, "env_steps_to_threshold": s_hit,
                     "gpu_mem_nvsmi_delta_mib": mem.get("nvsmi_delta_mib"),
                     "xla_peak_mib": (mem.get("xla_peak_bytes_in_use", -1) / 2**20) if mem else None,
                     "curve": curve})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results/scaling")
    p.add_argument("--threshold", type=float, required=True)
    p.add_argument("--budget-s", type=float, default=360)
    args = p.parse_args()
    root = Path(args.root)
    thr = load_throughput(root / "throughput")
    ppo = load_ppo(root / "ppo", args.threshold) if (root / "ppo").exists() else []

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for backend in sorted({r["backend"] for r in thr}):
        rs = [r for r in thr if r["backend"] == backend]
        x = [r["parallel"] for r in rs]
        y = [r["env_steps_per_s_mean"] for r in rs]
        err = [[r["env_steps_per_s_mean"] - r["env_steps_per_s_min"] for r in rs],
               [r["env_steps_per_s_max"] - r["env_steps_per_s_mean"] for r in rs]]
        label = {"mujoco-cpu": "MuJoCo CPU (x = worker processes)", "mjx-warp-gpu": "MJX, warp backend (GPU)",
                 "mjx-jax-gpu": "MJX, JAX backend (GPU)"}.get(backend, backend)
        ax[0].errorbar(x, y, yerr=err, marker="o", capsize=3, label=label)
    ax[0].set_xscale("log", base=2)
    ax[0].set_yscale("log")
    ax[0].set_xlabel("parallel environments (GPU) / processes (CPU)")
    ax[0].set_ylabel("env steps / s (50 Hz control, 10 physics substeps)")
    ax[0].set_title("G1 joystick env stepping throughput")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    cmap = plt.get_cmap("viridis")
    ns = sorted({r["num_envs"] for r in ppo})
    for r in ppo:
        c = cmap(ns.index(r["num_envs"]) / max(len(ns) - 1, 1))
        ax[1].plot([p_["wall_s"] for p_ in r["curve"]], [p_["episode/sum_reward"] for p_ in r["curve"]], color=c,
                   alpha=0.8, label=f"{r['num_envs']} envs" if r["seed"] == 0 else None)
    if ppo:
        ax[1].axhline(args.threshold, color="k", ls="--", lw=1, label=f"threshold {args.threshold:g}")
    ax[1].set_xlabel("wall-clock s (includes JIT compile)")
    ax[1].set_ylabel("mean training episode return")
    ax[1].set_title(f"PPO, same hyper-parameters, {args.budget_s:.0f} s budget per run")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(root / "scaling.png", dpi=110)

    agg = defaultdict(list)
    for r in ppo:
        agg[r["num_envs"]].append(r)
    ppo_summary = []
    for n, rs in sorted(agg.items()):
        hits = [r["wall_s_to_threshold"] for r in rs]
        ppo_summary.append({"num_envs": n, "seeds": len(rs),
                            "wall_s_to_threshold": hits,
                            "reached_in_all_seeds": all(h is not None for h in hits),
                            "train_env_steps_per_s": [r["train_env_steps_per_s"] for r in rs],
                            "best_return": [r["best_return"] for r in rs],
                            "gpu_mem_nvsmi_delta_mib": [r["gpu_mem_nvsmi_delta_mib"] for r in rs],
                            "xla_peak_mib": [r["xla_peak_mib"] for r in rs]})
    summary = {"threshold_return": args.threshold, "budget_s_per_run": args.budget_s,
               "throughput": thr, "ppo": ppo_summary}
    (root / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

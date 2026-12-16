"""Plots and a combined summary for locomotion, sim-to-sim and tracking results.

Reads only committed results files (results/...) and the training curves
copied into results/locomotion/curves and results/tracking.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

R = Path("results")


def read_curve(p: Path):
    return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]


def main():
    summary = {}
    # 1. locomotion training curves
    curves = sorted((R / "locomotion" / "curves").glob("*.jsonl"))
    if curves:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for c in curves:
            rows = read_curve(c)
            x = np.array([r["env_steps"] for r in rows]) / 1e6
            ax[0].plot(x, [r["episode/sum_reward"] for r in rows], label=c.stem)
            key = "episode/reward/tracking_lin_vel"
            if key in rows[0]:
                ax[1].plot(x, [r[key] for r in rows], label=c.stem)
        ax[0].set(xlabel="env steps (M)", ylabel="mean training episode return", title="G1 velocity-command PPO")
        ax[1].set(xlabel="env steps (M)", ylabel="episode sum of tracking_lin_vel term", title="linear-velocity tracking term")
        for a in ax:
            a.grid(alpha=0.3)
            a.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(R / "locomotion" / "training_curves.png", dpi=110)

    # 2. evaluation: DR ablation x test condition, plus CPU MuJoCo
    evals = {p.stem.replace("eval_", ""): json.loads(p.read_text()) for p in (R / "locomotion").glob("eval_*.json")}
    s2s = {p.stem.replace("cpu_mujoco_", ""): json.loads(p.read_text()) for p in (R / "sim2sim").glob("cpu_mujoco_*.json")}
    if evals:
        pols = sorted(evals)
        conds = ["nominal", "perturbed"]
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
        w = 0.25
        for j, metric in enumerate(["fall_rate", "lin_vel_err_mean_mps", "yaw_rate_err_mean_radps"]):
            for i, pol in enumerate(pols):
                vals = [evals[pol][c][metric] for c in conds]
                labels = ["MJX nominal", "MJX perturbed"]
                if pol in s2s:
                    vals.append(s2s[pol][metric])
                    labels.append("CPU MuJoCo nominal")
                ax[j].bar(np.arange(len(vals)) + (i - (len(pols) - 1) / 2) * w, vals, w, label=pol)
            ax[j].set_xticks(np.arange(len(labels)))
            ax[j].set_xticklabels(labels, fontsize=8)
            ax[j].set_title(metric)
            ax[j].grid(alpha=0.3, axis="y")
        ax[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(R / "locomotion" / "eval_ablation.png", dpi=110)
        summary["locomotion_eval"] = evals
        summary["sim2sim_cpu"] = s2s

    # 3. tracking curve
    tc = R / "tracking" / "curve.jsonl"
    if tc.exists():
        rows = read_curve(tc)
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        ax.plot(np.array([r["env_steps"] for r in rows]) / 1e6, [r["episode/sum_reward"] for r in rows])
        ax.set(xlabel="env steps (M)", ylabel="mean training episode return", title="DeepMimic-style tracking, CMU 02_01")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(R / "tracking" / "training_curve.png", dpi=110)
    for name in ("tracking/tracking_eval.json", "retarget/02_01_metrics.json"):
        if (R / name).exists():
            summary[name] = json.loads((R / name).read_text())
    (R / "summary.json").write_text(json.dumps(summary, indent=2))
    print("ok")


if __name__ == "__main__":
    main()

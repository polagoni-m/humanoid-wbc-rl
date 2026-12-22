# Design notes

## What it does

`humanoid-wbc-rl` trains velocity-command locomotion for a simulated Unitree G1 humanoid
(29 actuated DoF plus floating base) with Brax PPO on MuJoCo MJX, runs an ablation with and
without domain randomization and pushes, re-runs the trained policies in CPU MuJoCo
(sim-to-sim), measures parallel-env scaling on one laptop GPU, retargets a CMU motion-capture walk
onto the G1 with damped least-squares IK, and trains a first DeepMimic-style tracking policy that
does not yet complete its clip. Everything runs in simulation; no physical robot was involved. The
locomotion task (rewards, observations, randomizer) is MuJoCo Playground's `G1JoystickFlatTerrain`;
the harness, ablation, evaluation, sim-to-sim runner, env-scaling measurements, retargeting and tracking env
are written here. Despite the name, there is no classical whole-body QP controller: every
controller is an RL policy that outputs PD joint targets.

## How it works

```mermaid
flowchart LR
  subgraph loco["Locomotion"]
    PG["Playground G1JoystickFlatTerrain<br/>(MJX, Warp backend)"] --> TR["scripts/train_locomotion.py<br/>hwbc/ppo_runner.py"]
    TR --> EV["scripts/eval_locomotion.py<br/>nominal + perturbed"]
    TR --> S2S["scripts/sim2sim.py<br/>CPU mj_step"]
  end
  subgraph scale["Scaling"]
    THR["scripts/scaling_throughput.py"] --> AN["scripts/analyze_scaling.py"]
    SP["scripts/scaling_ppo.py"] --> AN
  end
  subgraph mimic["Retargeting + tracking"]
    CMU["data/cmu/02_01.amc"] --> PARSE["hwbc/asf_amc.py<br/>parser + FK"]
    PARSE --> RT["hwbc/retarget.py<br/>scaling + DLS IK"]
    RT --> REF["results/retarget/02_01_reference.npz"]
    REF --> TENV["hwbc/tracking_env.py<br/>hwbc/rewards.py"]
    TENV --> TT["scripts/train_tracking.py"]
  end
```

1. **PPO harness.** [hwbc/ppo_runner.py](../hwbc/ppo_runner.py) wraps Brax PPO (asymmetric
   actor-critic, 512-256-128 MLPs, 163,840 env steps per update) with local JSON-lines logging;
   [hwbc/compat.py](../hwbc/compat.py) re-adds `jax.device_put_replicated` for Brax 0.14 on JAX 0.12.
2. **Locomotion ablation.** [scripts/train_locomotion.py](../scripts/train_locomotion.py) trains
   `full_dr` (Playground randomizer plus pushes) and `no_dr`.
   [scripts/eval_locomotion.py](../scripts/eval_locomotion.py) evaluates both on the same 256
   seeded commands under nominal and perturbed conditions;
   [scripts/resummarize_eval.py](../scripts/resummarize_eval.py) recomputes summaries from the
   per-episode CSVs.
3. **Sim-to-sim.** [scripts/sim2sim.py](../scripts/sim2sim.py) rebuilds the observation, PD targets,
   control rate, gait phase and initial-state distribution in NumPy and steps C MuJoCo instead of
   MJX.
4. **Scaling.** [scripts/scaling_throughput.py](../scripts/scaling_throughput.py) times random-action
   env steps per backend and env count; [scripts/scaling_ppo.py](../scripts/scaling_ppo.py) runs
   PPO under a fixed 360 s budget per env count and seed;
   [scripts/analyze_scaling.py](../scripts/analyze_scaling.py) writes
   [results/scaling/summary.json](../results/scaling/summary.json).
5. **Retargeting.** [hwbc/asf_amc.py](../hwbc/asf_amc.py) parses ASF/AMC and runs forward
   kinematics (metres, Z-up); [hwbc/retarget.py](../hwbc/retarget.py) scales segments to robot
   lengths, solves per-frame IK on the floating-base model and computes the quality metrics;
   [scripts/retarget_clip.py](../scripts/retarget_clip.py) drives it. The mesh-free model
   [assets/g1/g1_nomesh.xml](../assets/g1/g1_nomesh.xml) is produced and checked by
   [scripts/export_g1_nomesh.py](../scripts/export_g1_nomesh.py).
6. **Tracking.** [hwbc/tracking_env.py](../hwbc/tracking_env.py) is an MJX env with residual
   actions around the reference, reference-state init, early termination and DeepMimic rewards
   from [hwbc/rewards.py](../hwbc/rewards.py); [scripts/train_tracking.py](../scripts/train_tracking.py)
   trains it.

## Key equations

**Per-segment scaling** ([hwbc/retarget.py](../hwbc/retarget.py), `scale_targets`). For segment
$(p, k)$ with mean human length $\bar L^h_k$ and robot length $L^r_k$:

$$\rho_k = \frac{L^r_k}{\bar L^h_k}, \qquad \hat x_k = \hat x_p + \rho_k\,(x_k - x_p), \qquad \hat x_0 = \bar\rho_{leg}\,x_0$$

so each robot segment keeps the human direction with the robot length; the root path is scaled by
the mean leg ratio $\bar\rho_{leg}$.

**Damped least-squares IK step** ([hwbc/retarget.py](../hwbc/retarget.py), `Retargeter.solve_frame`):

$$\Delta q = (J^\top J + \lambda I)^{-1} J^\top r, \qquad q \leftarrow \Pi_{limits}(q \oplus \Delta q)$$

$r$ stacks the 13 keypoint position residuals, pelvis and foot orientation residuals, a posture
prior $w_{post}(q_{default} - q)$ (base weight 0.02, raised on twist joints) and a smoothness term
$w_{smooth}(q_{prev} - q)$ with $w_{smooth} = 0.1$; $J$ is the stacked Jacobian, $\lambda = 10^{-2}$,
and $\Pi_{limits}$ clamps to joint limits after every step.

**Exp-kernel tracking terms** ([hwbc/rewards.py](../hwbc/rewards.py)):

$$r_{pose} = e^{-2\sum_j (q_j - q^{ref}_j)^2},\quad r_{vel} = e^{-0.01\sum_j(\dot q_j - \dot q^{ref}_j)^2},\quad r_{body} = e^{-10\,\overline{\lVert x_b - x_b^{ref}\rVert^2}}$$

$$r_{root} = e^{-(20\lVert p - p^{ref}\rVert^2 + 2\,\angle(Q, Q^{ref})^2)}$$

**Tracking reward** ([hwbc/rewards.py](../hwbc/rewards.py), `deepmimic_reward`):

$$r = 0.5\,r_{pose} + 0.1\,r_{vel} + 0.2\,r_{body} + 0.2\,r_{root} \in (0, 1]$$

set to 0 on early termination.

**Residual action** ([hwbc/tracking_env.py](../hwbc/tracking_env.py), `step`):

$$q^{target} = q^{ref}_{t+1} + 0.25\,a$$

**Locomotion evaluation errors** ([hwbc/rewards.py](../hwbc/rewards.py), `velocity_tracking_error`):

$$e_{lin} = \lVert v_{xy} - c_{xy}\rVert, \qquad e_{yaw} = |\omega_z - c_{\omega}|$$

averaged over upright steps after a 1 s settle window.

## Design choices

- **MJX Warp backend instead of the pure-JAX backend**, because it was faster on this GPU (at 2,048
  envs, 31,080 vs 5,820 env steps/s in the scaling summary).
- **Reused Playground's G1 task instead of writing new locomotion rewards**, so the work is the
  harness, ablation and evaluation protocol; the README states this split.
- **Same seeded commands for both policies and two conditions (nominal, perturbed)**, so the
  DR ablation compares robustness and nominal tracking on identical episodes.
- **Velocity errors over upright steps only**, after an earlier version counted early fallers as
  zero error and flattered `no_dr`.
- **Sim-to-sim by re-implementing the policy loop on C MuJoCo instead of re-using MJX**, so the
  contact pipeline and solver differ and the gap is visible; an observation-timing mismatch found
  in review was fixed and the table re-run.
- **Joint-limit projection after every IK step instead of a soft penalty**, giving zero violations
  by construction; posture priors on twist joints and a smoothness term reduce branch flips.
- **Residual actions around the reference, with reference-state init and early termination**, the
  DeepMimic recipe, so the tracking policy learns corrections rather than the whole motion.
- **Mesh-free model copy**, so CI and the tracking env need no external mesh assets; masses,
  inertias, joints and collision geoms are asserted equal.

## Limits and assumptions

- Simulation only; "sim-to-sim" means MJX to CPU MuJoCo with the same model, not transfer outside
  simulation.
- About 3.4 GPU-hours on a shared laptop GPU. Both locomotion policies (100.1M steps) are below
  Playground's default 200M-step budget; the DR policy's yaw tracking is weak.
- One training seed per ablation arm; seed-to-seed training variance was not measured. Perturbed
  fall rates are not bit-reproducible on the Warp backend (re-runs moved them by about 1-2 points).
- Sim-to-sim uses 64 episodes per policy; `no_dr` fell in 3 of 64 CPU episodes, which is weak
  evidence of a simulator gap.
- Scaling numbers were measured on a GPU shared with other jobs; the PPO threshold (-2.5) was
  chosen after the runs, and seed-0 runs were slowed for an unknown reason. Warp segfaulted at 512
  envs.
- Retargeting covers one 2.9 s clip, keeps feet level and leaves a joint-speed transient.
- The tracking policy completes 0 of 128 episodes; a known double rotation of the root angular
  velocity in its observation is left in place so the committed checkpoint matches its code.
- CI runs only CPU unit tests.

## Where the numbers come from

| Result | Value | Producing script | Output file |
|---|---|---|---|
| Warp throughput, 4,096 envs | 36,142 env steps/s mean (29,213-49,482) | [scripts/scaling_throughput.py](../scripts/scaling_throughput.py), [scripts/analyze_scaling.py](../scripts/analyze_scaling.py) | [results/scaling/summary.json](../results/scaling/summary.json) |
| JAX backend, 2,048 envs | 5,820 env steps/s | same | [results/scaling/summary.json](../results/scaling/summary.json) |
| PPO time to -2.5 return | 8,192 envs: 328 / 337 s (two seeds) | [scripts/scaling_ppo.py](../scripts/scaling_ppo.py) | [results/scaling/summary.json](../results/scaling/summary.json), `results/scaling/ppo/n*_s*/` |
| full_dr fall rate nominal / perturbed (seed 12345) | 0.000 / 0.121 | [scripts/eval_locomotion.py](../scripts/eval_locomotion.py) | [results/locomotion/eval_full_dr.json](../results/locomotion/eval_full_dr.json) |
| no_dr fall rate nominal / perturbed (seed 12345) | 0.000 / 0.535 | [scripts/eval_locomotion.py](../scripts/eval_locomotion.py) | [results/locomotion/eval_no_dr.json](../results/locomotion/eval_no_dr.json) |
| Nominal yaw-rate error full_dr / no_dr | 0.463 / 0.111 rad/s | [scripts/eval_locomotion.py](../scripts/eval_locomotion.py) | [results/locomotion/eval_full_dr.json](../results/locomotion/eval_full_dr.json), [eval_no_dr.json](../results/locomotion/eval_no_dr.json) |
| Second evaluation seed (777) | full_dr perturbed 0.160, no_dr 0.508 | [scripts/eval_locomotion.py](../scripts/eval_locomotion.py) | [results/locomotion/eval_seed777/](../results/locomotion/eval_seed777/) |
| Sim-to-sim no_dr on CPU MuJoCo | fall rate 0.047 (3 of 64) | [scripts/sim2sim.py](../scripts/sim2sim.py) | [results/sim2sim/cpu_mujoco_no_dr.json](../results/sim2sim/cpu_mujoco_no_dr.json) |
| Sim-to-sim full_dr on CPU MuJoCo | fall rate 0.000, lin 0.174 m/s | [scripts/sim2sim.py](../scripts/sim2sim.py) | [results/sim2sim/cpu_mujoco_full_dr.json](../results/sim2sim/cpu_mujoco_full_dr.json) |
| Retarget keypoint error mean / p95 / max | 1.38 / 3.26 / 17.5 cm | [scripts/retarget_clip.py](../scripts/retarget_clip.py) | [results/retarget/02_01_metrics.json](../results/retarget/02_01_metrics.json) |
| Retarget joint-limit violation | 0.0 rad | [scripts/retarget_clip.py](../scripts/retarget_clip.py) | [results/retarget/02_01_metrics.json](../results/retarget/02_01_metrics.json) |
| Tracking: clips completed, fraction tracked | 0 / 128, 33.0 % | [scripts/train_tracking.py](../scripts/train_tracking.py) | [results/tracking/tracking_eval.json](../results/tracking/tracking_eval.json) |

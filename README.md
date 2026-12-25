# humanoid-wbc-rl

![MuJoCo render of mocap walk retargeted onto the simulated G1](docs/media/demo.gif)

*MuJoCo render of the kinematic retargeting result: CMU mocap clip 02_01 (walk) retargeted onto the simulated Unitree G1 model, played back from committed `results/retarget/02_01_reference.npz` (stick/collision-geometry view; head sphere is a marker only; clip shown twice)*

Reinforcement-learning **velocity-command locomotion** for a simulated Unitree G1 humanoid (29 actuated DoF + floating base) in **MuJoCo MJX**, plus **kinematic motion retargeting** from human motion capture and a first, partial attempt at a full-body **motion-tracking** (imitation) policy (it does not yet complete its clip; see section 5). Everything here runs in simulation on one laptop GPU (RTX 4050 Laptop, 6 GB) under WSL2. Nothing was run on hardware.

**About the name.** "wbc" in the repository name refers to the project's goal of learned whole-body humanoid control. The repository does **not** implement whole-body control in the classical sense: there is no task-space / inverse-dynamics QP controller, no contact-force optimisation and no centroidal or operational-space control. Every controller here is an RL policy that outputs joint position targets for PD servos.

| Part | What it does | Main result file |
|---|---|---|
| Parallel-env scaling | Env stepping throughput and PPO wall-clock vs number of parallel MJX envs, GPU memory, CPU MuJoCo baseline | `results/scaling/summary.json`, `results/scaling/scaling.png` |
| Locomotion | Velocity-command walking with PPO (Brax) on MJX; ablation with vs without domain randomization + pushes | `results/locomotion/eval_*.json`, `eval_ablation.png` |
| Sim-to-sim | The MJX-trained policy run in classic C MuJoCo (`mj_step`) | `results/sim2sim/cpu_mujoco_*.json` |
| Retargeting | CMU MoCap ASF/AMC → G1 joint trajectory (per-segment scaling + joint-limit-aware damped least-squares IK) | `results/retarget/02_01_metrics.json` |
| Motion tracking | DeepMimic-style imitation policy for the retargeted clip | `results/tracking/tracking_eval.json` |

## Results

All numbers below are copied from files under `results/`, and each table names its source file. Hardware: one RTX 4050 Laptop GPU (6 GB) and a 12-thread laptop CPU, under WSL2. The GPU was shared with other jobs while these measurements ran, which shows up as run-to-run spread.

### 1. Parallel-env scaling (`results/scaling/summary.json`, `results/scaling/scaling.png`)

**Raw stepping throughput.** These runs use the G1 joystick env with random actions and no policy; one env step is 20 ms of control (10 physics substeps). Each Warp configuration ran 3 times in a fresh process and timed 300 steps after warm-up (the JAX-backend runs: 2 repeats of 100 steps; CPU: 3,000 steps per process).

| Backend | Parallel | env steps/s, mean (min–max) | XLA peak GPU memory |
|---|---|---|---|
| MJX, Warp backend | 128 | 14,005 (9,360–22,743) | 130 MiB |
| MJX, Warp backend | 256 | 12,833 (12,036–13,613) | 178 MiB |
| MJX, Warp backend | 1,024 | 29,941 (22,371–39,444) | 226 MiB |
| MJX, Warp backend | 2,048 | 31,080 (27,420–38,073) | 363 MiB |
| MJX, Warp backend | 4,096 | 36,142 (29,213–49,482) | 628 MiB |
| MJX, Warp backend | 8,192 | 32,396 (28,751–38,043) | 1,132 MiB |
| MJX, JAX backend (2 repeats) | 512 / 2,048 | 4,551 / 5,820 | 224 / 290 MiB |
| MuJoCo CPU, `mj_step` (processes) | 1 / 4 / 8 / 12 | 1,615 / 6,929 / 14,284 / 15,122 | – |

- **Best throughput.** On this laptop the Warp backend peaks at around 4,096 envs, about 36k env steps/s on average. At the one env count measured for both backends (2,048), Warp is about 5.3× the pure-JAX MJX backend (31.1k vs 5.8k); best against best (Warp at 4,096 vs JAX at 2,048) it is about 6×. The JAX backend was only measured at 512 and 2,048 envs.
- **GPU vs CPU.** Warp at 4,096 envs is about 2.4× the mean throughput of 12 CPU processes. Some CPU repeats reached 22.6k, and the best GPU repeat reached 49.5k, so both vary a lot run to run.
- **What this comparison is, and is not.** Neither number includes policy inference or learning. The GPU number is the full Playground `env.step` (physics plus observation, reward and termination); the CPU number is `mj_step` with random controls only, which favours the CPU side. It is a raw-simulation comparison, not a training-throughput comparison; the PPO table below gives training env steps/s.
- **Independent re-check** (`results/scaling/throughput_recheck/`, 2 repeats each, GPU still shared): 63.5k env steps/s at 1,024 envs and 71.2k at 4,096, roughly 2× the table means. The table is therefore a conservative, load-affected measurement; 4,096 envs again beat 1,024.
- **512 envs crashed.** The Warp backend segfaulted at exactly 512 envs in all 3 repeats; this is logged in `results/scaling/throughput_failures.jsonl` and excluded from the table. That file also records three CPU runs that failed once and were re-run.
- **GPU memory columns.** "XLA peak" is the JAX allocator peak. `nvidia-smi` deltas are also recorded, but they include other processes on the shared GPU.

**PPO wall-clock vs num_envs** (`results/scaling/ppo/n*_s*/`). Each run used the same PPO hyper-parameters (163,840 env steps per update at every num_envs), had domain randomization on, and was stopped by a fixed 360 s wall-clock budget (JIT compile included). Each configuration ran with 2 seeds. The threshold of -2.5 mean training return was chosen after the runs, as a level that some configurations reached within the budget.

| num_envs | Wall-clock to threshold (s), seed 0 / seed 1 | Training env steps/s, seed 0 / seed 1 | Best return | XLA peak |
|---|---|---|---|---|
| 128 | not reached / not reached | 7,556 / 18,845 | -3.67 / -2.99 | 1,014–1,060 MiB |
| 1,024 | not reached / 341 | 15,799 / 43,716 | -2.97 / -2.38 | 1,164 MiB |
| 2,048 | not reached / 318 | 17,299 / 47,499 | -2.80 / -2.35 | 1,298 MiB |
| 4,096 | not reached / 324 | 17,235 / 46,509 | -3.04 / -2.37 | 1,597 MiB |
| 8,192 | 328 / 337 | 42,526 / 44,082 | -2.43 / -2.50 | 2,242 MiB |

- **Seed-0 runs were slowed down.** At 128 to 4,096 envs the seed-0 runs got 2.5–3× fewer env steps/s than the seed-1 runs, and the cause is not known. My best guess is another workload on the shared GPU during that window, but this was not measured. Their time-to-threshold is therefore not comparable.
- **Short budget.** 360 s only covers the very start of training; the main runs below took about 34 minutes each.
- **Reading.** With 128 envs, the threshold is never reached in the budget. From 1,024 envs up, the faster (seed-1) run reaches it in 318–341 s, and at 8,192 envs both seeds do (328 / 337 s).
- **Post-hoc threshold.** Because -2.5 was picked after seeing the curves, these times are descriptive, not a pre-registered test. One run (8,192 envs, seed 1, best -2.4998) clears it by a hair. With 2 seeds and the seed-0 slowdown, the data do not rank 1,024 to 8,192 envs against each other.

### 2. Locomotion: domain-randomization ablation

**Training** (`results/locomotion/curves/`, `results/locomotion/training_curves.png`). Each policy trained for 100.1M env steps with 4,096 envs: 2,039 s for `full_dr` and 2,005 s for `no_dr`.

**Evaluation** (`results/locomotion/eval_full_dr.json`, `eval_no_dr.json`, per-episode CSVs, `eval_ablation.png`). 256 seeded 10 s episodes per cell (evaluation seed 12345), with the same commands for both policies. Each policy is **one training run (seed 0)**; seed-to-seed training variance was not measured.

| Policy | Test condition | Fall rate | Lin. vel error (m/s) | Yaw-rate error (rad/s) |
|---|---|---|---|---|
| full_dr (DR + pushes) | nominal | 0.000 | 0.170 | **0.463** |
| full_dr | perturbed (DR + pushes) | **0.121** | 0.242 | 0.504 |
| no_dr | nominal | 0.000 | 0.103 | **0.111** |
| no_dr | perturbed | **0.535** | 0.287 | 0.243 |

Velocity errors are averaged over episodes that have at least one upright step after the 1 s settle window (255 of 256 for full_dr perturbed, 239 of 256 for no_dr perturbed). An earlier version counted the early fallers as zero error, which flattered `no_dr` (perturbed lin. error 0.268 → 0.287, yaw 0.227 → 0.243).

**Second evaluation seed** (`results/locomotion/eval_seed777/`, seed 777, 256 new episodes per cell):

| Policy | nominal: fall rate / lin / yaw | perturbed: fall rate / lin / yaw |
|---|---|---|
| full_dr | 0.000 / 0.172 / 0.476 | 0.160 / 0.240 / 0.507 |
| no_dr | 0.035 / 0.112 / 0.119 | 0.508 / 0.307 / 0.247 |

**Reading:**
- **Domain randomization cuts the fall rate under pushes from 0.535 to 0.121** (seed 12345; 0.508 to 0.160 on seed 777). A fall here means the torso tips past horizontal or the feet touch each other or the opposite shin; the same rule applies to both policies.
- **The cost is nominal tracking.** For the DR policy, yaw-rate error is about **4× higher** (0.46–0.48 vs 0.11–0.12 rad/s) and linear-velocity error about 1.6× higher (0.17 vs 0.10–0.11 m/s). For scale, a robot that never turns would score 0.471 rad/s on the same seed-12345 commands, so at 100M steps the DR policy has not yet learned to turn well.
- **`no_dr` is not fall-free under nominal conditions.** It had 0 falls on the seed-12345 episodes but 9 of 256 (3.5 %) on the seed-777 episodes, most of them in the first second from the randomized initial pose. `full_dr` had 0 nominal falls on both seeds.
- **Run-to-run noise.** The perturbed condition is not bit-reproducible on the Warp backend: re-running the same seed-777 evaluation gave 14.5 % / 16.0 % (full_dr) and 49.6 % / 50.8 % (no_dr). Read the fall rates as ±2 percentage points or so.
- **Under-training.** Both policies are under-trained compared with Playground's default 200M-step budget for this task.

### 3. Sim-to-sim: MJX policy in CPU MuJoCo (`results/sim2sim/cpu_mujoco_*.json`)

Both rows of each pair use the same 64 commands (the first 64 of the seed-12345 list above); the MJX numbers are those 64 rows of the per-episode CSV.

| Policy | Simulator | Episodes | Fall rate | Lin. vel error (m/s) | Yaw-rate error (rad/s) |
|---|---|---|---|---|---|
| full_dr | MJX (Warp) | 64 | 0.000 | 0.175 | 0.415 |
| full_dr | MuJoCo CPU (`mj_step`) | 64 | 0.000 | 0.174 | 0.418 |
| no_dr | MJX (Warp) | 64 | 0.000 | 0.108 | 0.108 |
| no_dr | MuJoCo CPU (`mj_step`) | 64 | **0.047** (3 of 64) | 0.122 | 0.112 |

- **Conditions.** All rows are nominal: no pushes, no DR, no observation noise. The CPU runner draws its random initial states (pose, base velocity, gait frequency) from the same distribution as the MJX env but with NumPy, so the initial states are not the same draws.
- **Gap.** For `full_dr` the CPU result matches MJX closely. `no_dr` fell in 3 of 64 CPU episodes (two within the first second). Because `no_dr` also falls from some initial states in MJX (seed-777 row above), this is weak evidence of a simulator gap rather than proof of one.
- **Fix history.** An earlier version of `scripts/sim2sim.py` gave the policy last-action and gait-phase inputs one step ahead of what the MJX env gives (Playground builds the observation before it updates them) and used a different command list than stated. Both are fixed and the table was re-run; the GIFs in `results/media/` were rendered before this fix.

### 4. Motion retargeting (`results/retarget/02_01_metrics.json`, `results/media/retarget_02_01_reference.gif`)
Input: CMU subject 02 trial 01 (walk), 343 frames at 120 Hz, resampled to 143 frames at 50 Hz. IK runs on the CPU in about 2 s (1.8–2.5 s across runs; `ik_wall_s`). Re-running `scripts.retarget_clip` reproduces the committed trajectory exactly.

| Metric | Value |
|---|---|
| Keypoint position error, mean / p95 / max | 1.38 cm / 3.26 cm / 17.5 cm |
| Segment direction error, mean / max | 5.96° / 39.3° |
| Joint-limit violation (max) | 0.0 rad (enforced by projection) |
| Foot skate while within 2 cm of ground height | 0.125 m/s |
| Joint speed, p99 / max | 6.5 rad/s / 34.4 rad/s |

- **Speed spike.** The 34 rad/s peak is a short hip roll/yaw transient on the right leg near the start of the clip (around frame 10), where IK trades hip roll against hip yaw.
- **Spike handling.** A temporal-smoothness term and stronger posture priors on twist joints were added after an earlier version showed a 77 rad/s hip-yaw branch flip. They reduced the spike but did not remove it.

### 5. Motion tracking policy (`results/tracking/tracking_eval.json`, `results/tracking/training_curve.png`, `results/media/tracking_02_01_policy.gif`)
- **Training:** about 41M env steps with 4,096 envs, taking 859 s.
- **Evaluation:** 128 episodes, all starting at frame 0.

| Metric | Value |
|---|---|
| Episodes that track the full 2.86 s clip | **0 / 128** |
| Mean fraction of the clip tracked before early termination | 33.0 % |
| Mean body-position error (while tracking) | 11.7 cm |
| Mean joint-angle error (while tracking) | 0.095 rad |
| Mean root-position error (while tracking) | 6.4 cm |

**This is a negative / partial result.** The policy follows roughly the first third of the walking clip, then trips the early-termination limits; no episode completes the clip. The training return flattens after about 25M steps (`results/tracking/curve.jsonl`). The causes are likely the short training budget, the retargeting artifacts above, and a single non-cyclic clip. A review also found an observation bug: the root angular velocity in the tracking observation is rotated into the body frame twice (MuJoCo's free-joint `qvel[3:6]` is already body-frame). It is left in place, and marked in `hwbc/tracking_env.py`, so the committed checkpoint still matches its code; a retrain should fix it first.

### Training budget
All on the one laptop GPU, about 3.4 h in total:
- two locomotion runs: 67 min;
- tracking: 14 min;
- PPO scaling: 10 × 6 min;
- throughput sweep: about 43 min;
- smoke tests: about 15 min.

## How it works

### Environment and model
- **Robot:** Unitree G1 (29 DoF), from MuJoCo Playground 0.2.0's "feet-only collision" MJX scene (Apache-2.0), derived from the MuJoCo Menagerie model (BSD-3-Clause, see `assets/g1/`).
- **Locomotion task:** Playground's `G1JoystickFlatTerrain`, which provides the rewards, observations, termination and domain randomizer. My additions on top: the training/evaluation harness, the ablation, the seeded evaluation protocol, the CPU sim-to-sim runner and the scaling study.
- **Physics:** MJX with the MuJoCo Warp backend (`impl="warp"`). It was faster than the pure-JAX backend on this GPU; see the scaling results. Settings: 2 ms physics step, 50 Hz control (10 substeps), Newton solver with 3 iterations.
- **Mesh-free model:** `assets/g1/g1_nomesh.xml` is a mesh-free copy of the same model. Only the visual meshes are removed; masses, inertias, joints, actuators, sensors and collision geoms are unchanged. `scripts/export_g1_nomesh.py` asserts masses, inertias, joint ranges and model sizes; collision geoms, actuator gains, damping, armature and friction loss were also checked equal once by hand. The tracking env and the CPU tests/CI use it, so they need no external assets.

### PPO
- **Algorithm:** Brax PPO with an asymmetric actor-critic. The actor sees proprioception plus the command; the critic also sees privileged state.
- **Networks:** 512-256-128 MLPs.
- **Rollouts:** unroll 20, batch 256 × 32 minibatches (163,840 env steps per update), γ = 0.97, clip 0.2.
- **Normalization:** running observation normalization.
- **Logging:** local JSON lines only (`curve.jsonl`).

**Brax compatibility shim.** Brax 0.14 still calls `jax.device_put_replicated`, which JAX 0.12 removed. `hwbc/compat.py` adds a single-device replacement for it.

### Domain randomization ablation
- **`full_dr`:** trained with Playground's G1 randomizer plus random pushes. The randomizer covers:
  - floor friction U(0.4, 1.0);
  - joint friction loss ×U(0.5, 2);
  - armature ×U(1, 1.05);
  - link masses ×U(0.9, 1.1);
  - torso payload ±1 kg;
  - joint offsets ±0.05 rad.
  Pushes are a 0.1 to 2 m/s velocity kick every 5 to 10 s.
- **`no_dr`:** same task and hyper-parameters, with DR and pushes off.
- **Evaluation** (`scripts/eval_locomotion.py`):
  - 256 seeded episodes of 10 s;
  - commands sampled uniformly from vx ∈ [-1, 1] m/s, vy ∈ [-0.5, 0.5] m/s, yaw rate ∈ [-1, 1] rad/s, and held fixed for the whole episode;
  - observation noise off;
  - the same commands for both policies, under two conditions: *nominal* (no DR, no pushes) and *perturbed* (DR + pushes).
  - Metrics:
    - fall rate (terminated before 10 s: torso past horizontal, or foot-foot / foot-shin contact);
    - mean ‖v_xy − cmd_xy‖ and mean |yaw rate − cmd| over upright steps after a 1 s settle.

### Sim-to-sim
`scripts/sim2sim.py` rebuilds the policy's observation vector, PD targets, control rate, gait phase and initial-state distribution in plain Python. Physics is stepped with C MuJoCo (`mj_step`) instead of MJX, so the contact pipeline and solver implementation differ. It uses the first N commands of the MJX nominal evaluation's seeded list, with no pushes, DR or noise; the initial-state draws use NumPy and so differ from the MJX draws.

### Motion retargeting (`hwbc/asf_amc.py`, `hwbc/retarget.py`)
1. **Source data.** A CMU MoCap clip (subject 02, trial 01: walk, 120 Hz, 2.9 s; free to use, see `data/cmu/SOURCE.txt`) goes through my own ASF/AMC parser and forward kinematics. Rotations follow ASF's `C·R·C⁻¹` convention; units are converted to metres and the Y-up frame to Z-up.
2. **Resampling.** Keypoints are linearly interpolated and the root rotation slerped to 50 Hz, then the clip is canonicalized to start at the origin facing +x.
3. **Per-segment scaling.** Each chain is rebuilt with robot segment lengths and human segment directions; the root path is scaled by the leg-length ratio.
4. **IK.** Damped least-squares IK on the floating-base model, using MuJoCo Jacobians:
   - residuals: 13 keypoint positions, plus pelvis and foot orientation (feet kept level, yaw from the human foot);
   - regularization: a posture prior (stronger on twist DoFs such as hip yaw, waist and wrists) and temporal smoothness;
   - joint limits enforced by projection after every step, so there are zero violations by construction.
5. **Ground.** One constant vertical shift per clip puts the lowest ankle at standing height.

### Motion tracking (`hwbc/tracking_env.py`)
- **Rewards:** DeepMimic-style, r = 0.5·r_pose + 0.1·r_vel + 0.2·r_body + 0.2·r_root, with each term exp(−k·err²).
- **Actions:** residual, with PD target = q_ref(t+1) + 0.25·a.
- **Initialization:** reference-state init.
- **Early termination:** root-height error > 0.25 m, torso tipped over, or mean body error > 0.35 m.
- **Phase:** the clip phase lives in `data.time`, so Brax's cached-state auto-reset keeps phase and physics consistent.
- **Evaluation:** starts every episode at frame 0.

## Layout
```
hwbc/            asf_amc.py (parser+FK), retarget.py (scaling+IK+metrics), rewards.py,
                 tracking_env.py (MJX env), ppo_runner.py (Brax PPO + local logging), compat.py
scripts/         train_locomotion, eval_locomotion, sim2sim, retarget_clip, train_tracking,
                 scaling_throughput, scaling_ppo, analyze_scaling, plot_results, render_gif, export_g1_nomesh
tests/           CPU unit tests (parser/FK, scaling + IK + limits, reward terms, env reset/step shapes)
results/         raw eval JSON/CSV, training curves, plots, GIFs
assets/g1/       mesh-free G1 model + license notice;   data/cmu/  the CMU clip used
```

## Reproduce
```bash
python -m venv ~/venvs/hwbc && . ~/venvs/hwbc/bin/activate
pip install "jax[cuda12]" mujoco mujoco-mjx playground==0.2.0 brax matplotlib imageio scipy pytest
pip install -e . --no-deps
python -m scripts.retarget_clip
python -m scripts.train_locomotion --tag full_dr --timesteps 100000000 --num-envs 4096
python -m scripts.train_locomotion --tag no_dr --no-dr --no-push --timesteps 100000000 --num-envs 4096
python -m scripts.eval_locomotion --run runs/locomotion/full_dr      # and no_dr
python -m scripts.sim2sim --run runs/locomotion/full_dr              # and no_dr
python -m scripts.train_tracking --timesteps 40000000
JAX_PLATFORMS=cpu pytest -q
```
Checkpoints go to `runs/`, which git ignores.

## Limits (read these)
- **Simulation only.** No physical robot was involved, and no claim is made about transfer outside simulation. "Sim-to-sim" here means MJX → CPU MuJoCo with the same model.
- **Small compute budget.** About 3.4 GPU-hours on a shared laptop GPU. Both locomotion policies are under-trained, the DR policy's yaw tracking is weak, and the tracking policy does not complete its clip.
- **Task definition is Playground's.** The locomotion rewards, observations and DR ranges come from MuJoCo Playground's G1 task. This repo adds the harness, ablation, evaluation, sim-to-sim runner, scaling study, retargeting and the tracking env.
- **Retargeting scope.** One 2.9 s clip. Feet are kept level by design, so toe-off is flattened. There is no head, hand or finger retargeting. A transient joint-speed spike remains (see above).
- **Noisy scaling numbers.** Throughput and wall-clock were measured on a GPU shared with other jobs, and some seed-0 PPO runs were clearly slowed. The reward threshold was chosen after the runs. Read the min/max columns, not only the means.
- **Tooling caveats:**
  - The MJX Warp backend segfaulted at 512 envs on this setup.
  - Brax 0.14 needed a small shim for JAX 0.12 (`hwbc/compat.py`).
- **CI coverage.** CI runs only the CPU unit tests; training is not run in CI.
- **Single training seed per ablation arm.** `full_dr` and `no_dr` were each trained once (seed 0). The fall-rate gap is large compared with the evaluation's sampling error, but seed-to-seed training variance was not measured.

## Docs

- [Design notes](docs/DESIGN_NOTES.md): pipeline, key equations, design choices and where each result comes from.

## Licences and data
- This repository's own code: MIT (`LICENSE`).
- `assets/g1/g1_nomesh.xml`: a modified copy of MuJoCo Playground's G1 scene (Apache-2.0, `assets/g1/LICENSE_PLAYGROUND_APACHE2.txt`), which derives from the MuJoCo Menagerie Unitree G1 model (BSD-3-Clause, © Unitree Robotics, `assets/g1/LICENSE_UNITREE_G1_BSD3.txt`). The changes are listed in `assets/g1/NOTICE.txt` and in the file's header. The MIT licence does not cover these files.
- `data/cmu/`: from the CMU Graphics Lab Motion Capture Database (mocap.cs.cmu.edu), created with funding from NSF EIA-0196217; see `data/cmu/SOURCE.txt`.

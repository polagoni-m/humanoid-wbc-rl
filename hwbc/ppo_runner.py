"""Thin wrapper around Brax PPO with local JSON-lines logging (no external loggers)."""
from __future__ import annotations

import functools
import json
import pickle
import time
from pathlib import Path

from hwbc import compat  # noqa: F401  (must come before brax PPO is used)
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo


def _to_float(v):
    try:
        return float(v)
    except Exception:
        return None


def run_ppo(env, ppo_params: dict, out_dir: Path, *, seed: int, randomization_fn=None,
            wrap_env_fn=None, metrics_every: int = 2_000_000, num_snapshots: int = 10,
            extra_meta: dict | None = None):
    """Train and log. Returns (make_inference_fn, params, log_rows).

    Every `metrics_every` env steps the mean return of the last completed
    training episodes is appended to out_dir/curve.jsonl together with wall
    time since the call started (so wall time includes JIT compilation).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    params = dict(ppo_params)
    net_cfg = params.pop("network_factory")
    network_factory = functools.partial(ppo_networks.make_ppo_networks, **net_cfg)
    rows: list[dict] = []
    t0 = time.time()
    curve = open(out_dir / "curve.jsonl", "w")

    def progress(step, metrics):
        if "episode/sum_reward" not in metrics:
            return
        row = {"wall_s": time.time() - t0, "env_steps": int(step)}
        for k, v in metrics.items():
            if k.startswith("episode/"):
                f = _to_float(v)
                if f is not None:
                    row[k] = f
        rows.append(row)
        curve.write(json.dumps(row) + "\n")
        curve.flush()

    def save_params(step, make_policy, p):
        with open(out_dir / "params.pkl", "wb") as f:
            pickle.dump(p, f)

    params.update(
        num_evals=num_snapshots,
        run_evals=False,
        log_training_metrics=True,
        training_metrics_steps=metrics_every,
    )
    meta = {"seed": seed, "ppo": {k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in params.items()},
            "network": {k: list(v) if isinstance(v, tuple) else v for k, v in net_cfg.items()}}
    meta.update(extra_meta or {})
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))  # rewritten with wall time at the end
    train_fn = functools.partial(ppo.train, **params, network_factory=network_factory,
                                 randomization_fn=randomization_fn, progress_fn=progress,
                                 policy_params_fn=save_params, seed=seed)
    kwargs = {"environment": env}
    if wrap_env_fn is not None:
        kwargs["wrap_env_fn"] = wrap_env_fn
    make_inference_fn, final_params, _ = train_fn(**kwargs)
    meta["train_wall_s"] = time.time() - t0
    curve.close()
    with open(out_dir / "params.pkl", "wb") as f:
        pickle.dump(final_params, f)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return make_inference_fn, final_params, rows


def load_policy(params_path, obs_size, action_size, net_cfg: dict, deterministic=True):
    """Rebuild an inference function from a saved params pickle."""
    with open(params_path, "rb") as f:
        params = pickle.load(f)
    cfg = {k: tuple(v) if isinstance(v, list) else v for k, v in net_cfg.items()}
    nets = ppo_networks.make_ppo_networks(obs_size, action_size,
                                          preprocess_observations_fn=running_statistics.normalize, **cfg)
    make_inference = ppo_networks.make_inference_fn(nets)
    return make_inference(params, deterministic=deterministic)

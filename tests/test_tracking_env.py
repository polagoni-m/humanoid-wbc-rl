"""Reset/step shape and consistency checks for the MJX tracking env (CPU, impl='jax')."""
import numpy as np
import pytest

pytest.importorskip("flax")

import jax  # noqa: E402
import jax.numpy as jp  # noqa: E402
import mujoco  # noqa: E402

from hwbc.tracking_env import DEFAULT_XML, G1Tracking, default_config, quat_rotate_inv  # noqa: E402


@pytest.fixture(scope="module")
def env():
    m = mujoco.MjModel.from_xml_path(str(DEFAULT_XML))
    q0 = m.keyframe("knees_bent").qpos.copy()
    T = 12
    qpos = np.repeat(q0[None], T, 0)
    qpos[:, 0] = np.linspace(0, 0.2, T)  # slow forward drift
    qvel = np.zeros((T, m.nv))
    qvel[:, 0] = 0.2 / ((T - 1) * 0.02)
    cfg = default_config()
    cfg.impl = "jax"
    return G1Tracking(config=cfg, ref={"qpos": qpos, "qvel": qvel})


def test_quat_rotate_inv_matches_matrix():
    rng = np.random.default_rng(0)
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    v = rng.normal(size=3)
    np.testing.assert_allclose(np.asarray(quat_rotate_inv(jp.asarray(q), jp.asarray(v))), R.reshape(3, 3).T @ v,
                               atol=1e-5)


def test_reset_step_shapes(env):
    s = jax.jit(env.reset)(jax.random.PRNGKey(0))
    obs_dim = s.obs["state"].shape[0]
    assert obs_dim == 1 + 3 + 3 + 3 + 29 * 4 + 3 + 2
    assert s.data.qpos.shape == (36,)
    s2 = jax.jit(env.step)(s, jp.zeros(env.action_size))
    assert s2.obs["state"].shape == (obs_dim,)
    assert s2.reward.shape == () and s2.done.shape == ()
    assert int(s2.info["t"]) == min(int(s.info["t"]) + 1, env.clip_len - 1)
    assert np.isfinite(np.asarray(s2.obs["state"])).all()
    assert 0.0 <= float(s2.reward) <= 1.0


def test_reward_is_one_on_reference(env):
    s = env.reset(jax.random.PRNGKey(1))
    t = s.info["t"]
    data = s.data.replace(qpos=env._ref_q[t], qvel=env._ref_qd[t])
    data = mujoco.mjx.forward(env.mjx_model, data)
    terms, body_err = env.reward_terms(data, t)
    assert float(body_err) < 1e-4
    for k, v in terms.items():
        assert float(v) > 0.999, k


def test_vmapped_batch(env):
    keys = jax.random.split(jax.random.PRNGKey(2), 3)
    s = jax.jit(jax.vmap(env.reset))(keys)
    assert s.obs["state"].shape[0] == 3
    s = jax.jit(jax.vmap(env.step))(s, jp.zeros((3, env.action_size)))
    assert s.reward.shape == (3,)

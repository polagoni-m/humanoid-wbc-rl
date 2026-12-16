import jax.numpy as jnp
import numpy as np

from hwbc import rewards


def test_perfect_tracking_gives_one():
    q = jnp.arange(5.0)
    x = jnp.ones((4, 3))
    quat = jnp.array([1.0, 0, 0, 0])
    terms = {
        "pose": rewards.joint_pose_reward(q, q),
        "vel": rewards.joint_vel_reward(q, q),
        "body": rewards.body_pos_reward(x, x),
        "root": rewards.root_reward(x[0], x[0], quat, quat),
    }
    for v in terms.values():
        assert np.isclose(float(v), 1.0)
    assert np.isclose(float(rewards.deepmimic_reward(terms)), 1.0)


def test_rewards_decrease_with_error_and_stay_positive():
    q_ref = jnp.zeros(29)
    prev = 1.0
    for e in [0.05, 0.1, 0.3, 1.0]:
        r = float(rewards.joint_pose_reward(q_ref + e, q_ref))
        assert 0.0 < r < prev
        prev = r


def test_pose_reward_value():
    r = rewards.joint_pose_reward(jnp.array([0.1, -0.2]), jnp.zeros(2), scale=2.0)
    assert np.isclose(float(r), np.exp(-2.0 * 0.05))


def test_quat_angle():
    a = 0.6
    q = jnp.array([np.cos(a / 2), 0, 0, np.sin(a / 2)])
    assert np.isclose(float(rewards.quat_angle(q, jnp.array([1.0, 0, 0, 0]))), a, atol=1e-6)
    # q and -q are the same rotation
    assert np.isclose(float(rewards.quat_angle(q, -q)), 0.0, atol=1e-3)


def test_weights_sum_to_one():
    assert np.isclose(sum(rewards.DEFAULT_WEIGHTS.values()), 1.0)


def test_velocity_tracking_error():
    lin, ang = rewards.velocity_tracking_error(jnp.array([0.5, 0.0]), jnp.array([0.8, 0.4]),
                                               jnp.array(0.2), jnp.array(-0.1))
    assert np.isclose(float(lin), 0.5)
    assert np.isclose(float(ang), 0.3)

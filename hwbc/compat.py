"""Compatibility shim: Brax 0.14 PPO still calls jax.device_put_replicated,
which newer JAX releases removed. This project trains on a single GPU, so the
replacement stacks a leading device axis of size len(devices) and places the
result on the first device (what pmap over one device expects).
"""
import jax
import jax.numpy as jnp


def _device_put_replicated(x, devices):
    devices = list(devices)
    if len(devices) != 1:
        raise NotImplementedError("shim supports a single device only")
    stacked = jax.tree_util.tree_map(lambda a: jnp.expand_dims(jnp.asarray(a), 0), x)
    return jax.device_put(stacked, devices[0])


def install():
    try:
        jax.device_put_replicated  # noqa: B018
    except AttributeError:
        jax.device_put_replicated = _device_put_replicated


install()

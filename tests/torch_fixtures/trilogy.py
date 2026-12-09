"""One function three times: NumPy, JAX and torch, each checked by its own rules."""
import jax.numpy as jnp
import numpy as np
import torch
from numty import F64, batch, features
from numty.jax import F32 as JF32
from numty.torch import F32 as TF32


def centre_numpy(x: F64[batch, features]) -> F64[batch, features]:
    return x - x.mean(axis=0)


def centre_jax(x: JF32[batch, features]) -> JF32[batch, features]:
    return x - x.mean(axis=0)


def centre_torch(x: TF32[batch, features]) -> TF32[batch, features]:
    return x - x.mean(dim=0)


reveal_type(centre_numpy(np.zeros((8, 3))))
reveal_type(centre_jax(jnp.zeros((8, 3))))
reveal_type(centre_torch(torch.zeros(8, 3)))
reveal_type(np.zeros((8, 3)).sum())
reveal_type(jnp.zeros((8, 3)).sum())
reveal_type(torch.zeros(8, 3).sum())
reveal_type(np.arange(4) / 2)
reveal_type(jnp.arange(4) / 2)
reveal_type(torch.arange(4) / 2)
np.zeros((8, 3)) @ np.zeros((8, 3))
jnp.zeros((8, 3)) @ jnp.zeros((8, 3))
torch.zeros(8, 3) @ torch.zeros(8, 3)
centre_numpy(torch.zeros(8, 3))
centre_torch(jnp.zeros((8, 3)))

"""NumPy and torch in one file: each keeps its own rules."""
import numpy as np
import torch
from numty import F64, batch, features
from numty.torch import F32

a = np.zeros((2, 3))
t = torch.zeros(2, 3)

reveal_type(a)
reveal_type(t)
reveal_type(np.arange(4))
reveal_type(torch.arange(4))
reveal_type(a.sum())
reveal_type(t.sum())
reveal_type(np.ones(3, dtype=np.int32) + 1.5)
reveal_type(torch.ones(3, dtype=torch.int32) + 1.5)
reveal_type(np.ones(3, dtype=np.int64) / 2)
reveal_type(torch.ones(3, dtype=torch.int64) / 2)
reveal_type(a @ np.ones((3, 5)))
reveal_type(t @ torch.ones(3, 5))
reveal_type(torch.from_numpy(a))
reveal_type(t.numpy())
reveal_type(np.squeeze(np.ones((2, 1)), axis=1))
reveal_type(torch.squeeze(torch.ones(2, 1), dim=1))


def numpy_side(x: F64[batch, features]) -> F64[batch]:
    return x.mean(axis=1)


def torch_side(x: F32[batch, features]) -> F32[batch]:
    return x.mean(dim=1)


reveal_type(numpy_side(a))
reveal_type(torch_side(t))
reveal_type(numpy_side(t.double().numpy()))
reveal_type(torch_side(torch.from_numpy(a).float()))
a @ a
t @ t
np.squeeze(a, axis=1)
torch.squeeze(t, dim=1)
a[::-1]
t[::-1]

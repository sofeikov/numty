"""End-to-end NumPy stateful layer demo: Generic Linear, MLP, and derived PadLinear (#563, #28)."""
from typing import Generic, TypeVar

import numpy as np

from numty import F64, batch

I = TypeVar("I", bound=int)
H = TypeVar("H", bound=int)
O = TypeVar("O", bound=int)


class Linear(Generic[I, O]):
    def __init__(self, in_features: I, out_features: O) -> None:
        self.w = np.zeros((in_features, out_features))
        self.b = np.zeros((out_features,))

    def __call__(self, x: F64[batch, I]) -> F64[batch, O]:
        return x @ self.w + self.b


class MLP(Generic[I, H, O]):
    def __init__(self, in_f: I, hid_f: H, out_f: O) -> None:
        self.fc1 = Linear(in_f, hid_f)
        self.fc2 = Linear(hid_f, out_f)

    def __call__(self, x: F64[batch, I]) -> F64[batch, O]:
        return self.fc2(np.maximum(self.fc1(x), 0.0))


mlp = MLP(784, 128, 10)
reveal_type(mlp(np.zeros((32, 784))))
mlp(np.zeros((32, 100)))  # wrong input feature size

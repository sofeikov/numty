"""MLX's own functions, given where a `Callable` of `mx.array` is declared."""
from collections.abc import Callable
from typing import TypeVar

import mlx.core as mx
import mlx.nn as nn

from numty.mlx import F32, I32

N = TypeVar("N", bound=int)


def apply(f: Callable[[mx.array], mx.array], x: mx.array) -> mx.array:
    return f(x)


def squash(x: F32[N], smooth: bool) -> F32[N]:
    f = mx.sigmoid if smooth else mx.tanh
    reveal_type(f(x))
    return f(x)


def same(f: Callable[[F32[N]], F32[N]], x: F32[N]) -> F32[N]:
    return f(x)


def count(x: F32[N]) -> I32[N]:
    return x.astype(mx.int32)


table: dict[str, Callable[[mx.array], mx.array]] = {"tanh": mx.tanh, "relu": nn.relu}
apply(mx.tanh, mx.ones(3)), apply(table["relu"], squash(mx.ones(3), True))
same(count, mx.ones(3))

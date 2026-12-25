"""`mx.vmap` of a function written for one row."""
import mlx.core as mx
from numty.mlx import F32

from numty import N


def total(v: F32[N]) -> F32[()]:
    return mx.sum(v)


@mx.vmap
def double(v: F32[N]) -> F32[N]:
    return v * 2


x = mx.ones((5, 3))
reveal_type(mx.vmap(total)(x))
reveal_type(double(x)[1, 2])
mx.vmap(total)(x, x)

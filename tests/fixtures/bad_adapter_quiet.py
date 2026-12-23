"""Shape errors that get no adapter note: nothing is proven, or more than one pipeline would do (issue 597)."""
from typing import Any, Generic, TypeVar, TypeVarTuple, overload

import numpy as np

from numty import F32

T = TypeVar("T", bound=int)
H = TypeVar("H", bound=int)
D = TypeVar("D", bound=int)
N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
K = TypeVar("K", bound=int)
Ts = TypeVarTuple("Ts")


def two_squares(x: F32[N, N, M]) -> F32[N, M, N]:
    return x


def other_names(x: F32[N, M]) -> F32[M, K]:
    return x


def other_count(x: F32[N, 4]) -> F32[2, N]:
    return x


def run(x: F32[*Ts, N, M]) -> F32[*Ts, M, N]:
    return x


def dynamic(x: F32[int, N]) -> F32[N, int]:
    return x


def anything(x: F32[N, Any, 3]) -> F32[3, N, Any]:
    return x


def unknown(x: F32[N], y: F32[M, 3]) -> F32[3, M]:
    return y[x[0] > 1:]


def dtype_only(x: np.ndarray[tuple[N, M], np.dtype[np.float64]]) -> F32[N, M]:
    return x


def scrambled(x: F32[2, 6]) -> F32[3, 4]:
    return x


def one_member(x: F32[N, M], y: F32[M, K], first: bool) -> F32[M, N]:
    z = x if first else y
    return z


def in_a_tuple(x: F32[N, M]) -> tuple[F32[M, N], int]:
    return x, 1


def heads(q: F32[H, T, D], w: F32[K, H]) -> None: ...


def not_bound(x: F32["T N*M"], w: F32[4, int]) -> None:
    heads(x, w)


def renamed(x: F32["N M"]) -> None:
    turned(x)


def turned(x: F32[M, 3, N]) -> None: ...


@overload
def pick(x: F32[N, 3]) -> int: ...
@overload
def pick(x: F32[N, 4]) -> str: ...
def pick(x: Any) -> Any: ...


def overloaded(x: F32[3, N]) -> None:
    pick(x)


class Layer(Generic[N]):
    def step(self, x: F32["N+1", 3]) -> None: ...


def of_the_class(layer: Layer[K], x: F32[3, "N+1"]) -> None:
    layer.step(x)


def silenced(x: F32[N, M]) -> F32[M, N]:
    return x  # type: ignore[return-value]


def silenced_call(x: F32[3, N]) -> None:
    second(x)  # type: ignore


def second(x: F32[N, 3]) -> None: ...


def merged(x: F32[N, M]) -> F32[M, N]:
    return x.reshape(-1)


def merged_literals(x: F32[3, 4]) -> F32[4, 3]:
    return x.ravel()


def merged_local(x: F32[N, H, T, D]) -> F32["N T H*D"]:
    n, h, t, d = x.shape
    y = x.reshape(n, h * t, d)
    return y


def merged_parameter(x: F32["N*M"], y: F32[M, N]) -> F32[N, M]:
    x = y.reshape(-1)
    return x


def written_the_other_way(x: F32["N*M"]) -> F32[M, N]:
    return x


def may_be_none(x: F32[N, M] | None) -> F32[M, N] | None:
    return x


def right(x: F32[N, M]) -> F32[M, N]:
    return x.T

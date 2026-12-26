"""A size that no argument of a call gives is unknown: a function given to `map` or `submit`, a parameter left out."""
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import TYPE_CHECKING, Any, Generic, ParamSpec, TypeVar

import numpy as np

from numty import F64, M, N

if TYPE_CHECKING:
    from typing import reveal_type
else:
    def reveal_type(x):
        print(np.shape(x))
        return x

P = ParamSpec("P")
R = TypeVar("R")
T = TypeVar("T")


def load(path: str) -> np.ndarray:
    return np.ones((len(path), 3))


def turned(x: F64["n d"]) -> F64["d n"]:
    return x.T


def turned_too(x: F64[N, M]) -> F64[M, N]:
    return x.T


def solve(a: F64["n n"], b: F64["n k"] | None = None) -> F64["n k"]:
    return np.ones((len(a), 1)) if b is None else np.linalg.solve(a, b)  # type: ignore[return-value]


def solve_too(a: F64[N, N], b: F64[N, M] | None = None) -> F64[N, M]:
    return np.ones((len(a), 1)) if b is None else np.linalg.solve(a, b)  # type: ignore[return-value]


def apply(f: Callable[[T], R], x: T) -> R:
    return f(x)


def counted(f: Callable[P, R]) -> Callable[P, tuple[R, int]]:
    return lambda *args, **kwargs: (f(*args, **kwargs), 1)


class Task(Generic[P, R]):
    def __init__(self, f: Callable[P, R]) -> None:
        self.f = f

    def run(self, *args: P.args, **kwargs: P.kwargs) -> R:
        return self.f(*args, **kwargs)


class Solver:
    def solve(self, a: F64["n n"], b: F64["n k"] | None = None) -> F64["n k"]:
        return solve(a, b)


@counted
def solve_counted(a: F64["n n"], b: F64["n k"] | None = None) -> F64["n k"]:
    return solve(a, b)


# The arrays have no rank.
parts = [load(p) for p in ["a", "bc"]]
flat = list(map(turned, parts))
flat_too = [q for q in map(turned_too, parts)]
applied = apply(turned, parts[0])
ran = Task(turned).run(parts[0])
chosen = {"turned": turned}["turned"](parts[0])
made = partial(turned)(parts[1])
with ThreadPoolExecutor() as pool:
    queued = pool.submit(turned, parts[1])
    job = pool.submit(solve, load("abc"))
    wide = pool.submit(turned, np.ones((2, 5))).result()
    pool.submit(turned, np.ones(3))  # E: arg-type
print(np.concatenate(flat, axis=1).shape, flat_too[0].shape, applied.shape, ran.shape, chosen.shape, made.shape)
print(queued.result().shape, job.result().shape)

# Nothing gives `k`.
a: F64[Any, Any] = np.eye(3)
direct, direct_too, method = solve(a), solve_too(a), Solver().solve(a)
again, times = solve_counted(a)
later, _ = counted(solve)(a)
print(direct.shape, direct_too.shape, method.shape, again.shape, times, later.shape, partial(solve, a)().shape)
reveal_type(solve(np.eye(3)))
reveal_type(solve(np.eye(3), np.ones((3, 2))))
reveal_type(wide)
wide + np.ones((2, 5)) if len(parts) == 9 else None  # E: numty-broadcast
solve(np.eye(3)) @ np.ones(1)
solve(np.eye(3)) + np.ones((4, 1)) if len(parts) == 9 else None  # E: numty-broadcast
list(map(turned, [np.ones(3)])) if len(parts) == 9 else None  # E: arg-type

"""A lambda in a call whose size comes from a list, a tuple, `*args` or an object, not from an array."""
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, TypeVar

import numpy as np

from numty import F64, M, N

if TYPE_CHECKING:
    from typing import reveal_type
else:
    def reveal_type(x):
        print(np.shape(x))
        return x

K = TypeVar("K", bound=int)


@dataclass
class Box(Generic[N]):
    x: F64[N]


def each(xs: list[F64[N]], f: Callable[[F64[N]], F64[N]]) -> list[F64[N]]:
    return [f(x) for x in xs]


def star(f: Callable[[F64[N]], F64[N]], *xs: F64[N]) -> F64[N]:
    return f(xs[0])


def first(xs: tuple[F64[N], F64[M]], f: Callable[[F64[N]], F64[N]]) -> F64[N]:
    return f(xs[0])


def held(b: Box[N], f: Callable[[F64[N]], F64[N]], g: Callable[[F64[N]], F64[N]]) -> F64[N]:
    return g(f(b.x))


def pipe(xs: list[F64[N]], f: Callable[[F64[N]], F64[M]], g: Callable[[F64[M]], F64[K]]) -> F64[K]:
    return g(f(xs[0]))


def inside(vs: list[F64[K]]) -> F64[K]:
    each(vs, lambda z: z[1:]) if len(vs) == 9 else None  # type: ignore[return-value]  # E: arg-type
    return each(vs, lambda z: z * 2)[0]


xs = [np.ones(4), np.ones(4)]
reveal_type(each(xs, lambda z: z * 2)[0])
reveal_type(star(lambda z: z * 2, *xs))
reveal_type(first((np.ones(4), np.ones(3)), lambda z: z * 2))
reveal_type(held(Box(np.ones(4)), lambda z: z * 2, lambda z: z + 1))
print(pipe(xs, lambda z: z[1:], lambda z: z[1:]).shape, inside(xs).shape, len(each([], lambda z: z * 2)))
if len(xs) == 9:
    each(xs, lambda z: z[1:])  # type: ignore[return-value]  # E: arg-type
    star(lambda z: z[1:], np.ones(4))  # type: ignore[return-value]  # E: arg-type
    held(Box(np.ones(4)), lambda z: z * 2, lambda z: z[1:])  # type: ignore[return-value]  # E: arg-type
    each(xs, lambda z: z * 2)[0] + np.ones(9)  # E: numty-broadcast

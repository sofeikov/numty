"""A formula in a result whose size name only a class, a container or a function gives."""
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, Literal, NamedTuple, TypedDict, TypeVar

import numpy as np

from numty import F64

if TYPE_CHECKING:
    from typing import reveal_type
else:
    def reveal_type(x):
        print(np.shape(getattr(x, "a", x)))
        return x

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
K = TypeVar("K", bound=int)
L = TypeVar("L", bound=int)
P = TypeVar("P", bound=int)
Q = TypeVar("Q", bound=int)


@dataclass
class Box(Generic[N]):
    x: F64[N]


class Shorter(Box["N-1"], Generic[N]):  # type: ignore[valid-type]
    pass


class Knots(NamedTuple, Generic[N]):
    x: F64[N]


class Hist(TypedDict, Generic[N]):
    counts: F64[N]
    edges: F64["N+1"]


class Mat(Generic[N, M]):
    def __init__(self, a: F64[N, M]) -> None:
        self.a = a

    def kron(self, o: "Mat[K, L]") -> "Mat['N*K', 'M*L']":
        return Mat(np.kron(self.a, o.a))

    def cat(self, o: "Mat[N, K]") -> "Mat[N, 'M+K']":
        return Mat(np.hstack([self.a, o.a]))


def diffs(b: Box[N]) -> F64["N-1"]:
    return np.diff(b.x)


def optional(b: Box[N] | None, x: F64[3]) -> F64["N-1"] | None:
    return None if b is None else np.diff(b.x)


def steps(k: Knots[N]) -> F64["N-1"]:
    return np.diff(k.x)


def listed(xs: Sequence[F64[N]]) -> F64["N-1"]:
    return np.diff(xs[0])


def starred(*xs: F64[N]) -> F64["N-1"]:
    return np.diff(xs[0])


def named(**xs: F64[N]) -> F64["2*N"]:
    return np.append(xs["a"], xs["a"])


def joined(xs: tuple[F64[N], F64[M]]) -> F64["N+M"]:
    return np.concatenate(xs)


def called(f: Callable[[], F64[N]]) -> F64["N-1"]:
    return np.diff(f())


def longer(xs: list[F64[N]], ys: list[F64[M]]) -> tuple[F64["N+1"], F64["M+1"]]:
    return np.append(xs[0], 1.0), np.append(ys[0], 1.0)


def hist(x: F64[N]) -> Hist[N]:
    return {"counts": x, "edges": np.append(x, 0.0)}


def use(x: F64[P], y: F64[Q]) -> F64["P-1"]:
    box = Box(x)

    def made() -> F64[P]:
        return x

    joined((x, y)) + np.append(y, x)
    named(a=x, b=x) + np.append(x, x)
    called(made) + listed([x, x]) + listed((x,)) + steps(Knots(x)) + starred(x, x)
    first, second = longer([x], [y])
    first[1:] + x
    second[1:] + y
    h = hist(x)
    np.diff(h["edges"]) + h["counts"] + x
    optional(box, np.ones(3))
    return diffs(box) + diffs(Box(x))


def wrong(x: F64[P], y: F64[Q]) -> F64[P]:
    first, second = longer([x], [y])
    first + second if len(x) == len(y) else None  # E: numty-names
    hist(x)["edges"] + x if len(x) == 1 else None  # E: numty-broadcast
    return diffs(Box(x))  # E: return-value


def unknown(s: Shorter[P], x: F64[P], either: Box[P] | Box[Literal[4]]) -> None:
    reveal_type(diffs(s))
    reveal_type(diffs(Box(x[x > 0])))
    reveal_type(starred(*[x, x]))
    either.x[1:] - np.diff(either.x)


def unread(xs: list[F64[int]], ys: list[F64[int]]) -> None:
    first, second = longer(xs, ys)
    reveal_type(first)
    reveal_type(second)
    print((first - np.diff(second)).shape)
    left, right = ends(xs)
    reveal_type(left - right)
    left - np.diff(right) if len(xs) > 1 else None  # E: numty-names


def ends(xs: list[F64[N]]) -> tuple[F64["N+1"], F64["N+1"]]:
    return np.append(xs[0], 1.0), np.append(xs[-1], 1.0)


print(use(np.ones(3), np.ones(4)).shape, wrong(np.ones(3), np.ones(4)).shape)
unknown(Shorter(np.ones(2)), np.ones(3), Box(np.ones(4)))
m = Mat(np.ones((2, 3)))
reveal_type(m.kron(m).a)
reveal_type(m.cat(Mat(np.ones((2, 5)))).a)
reveal_type(hist(np.ones(5))["edges"])
reveal_type(listed([np.ones(3), np.ones(3)]))
unread([np.ones(2)], [np.ones(3)])

"""Sizes behind a `*Ts` in a formal are read from the end of the argument."""
from typing import TypeVar, TypeVarTuple, Unpack

from numty import F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
A = TypeVar("A", bound=int)
B = TypeVar("B", bound=int)
Ts = TypeVarTuple("Ts")
Us = TypeVarTuple("Us")


def swap(x: F64[Unpack[Ts], K, N]) -> F64[Unpack[Ts], N, K]: raise NotImplementedError
def grow(x: F64[Unpack[Ts], K, "N+1"]) -> F64[Unpack[Ts], "N+2", "2*K"]: raise NotImplementedError
def last(x: F64[Unpack[Ts], K]) -> F64[Unpack[Ts], "2*K"]: raise NotImplementedError
def mid(x: F64[K, Unpack[Ts], N]) -> F64[N, Unpack[Ts], "2*K"]: raise NotImplementedError
def pair(x: F64[Unpack[Ts], K, N], y: F64[N]) -> F64[Unpack[Ts], K]: raise NotImplementedError
def same(x: F64[Unpack[Ts], N, N]) -> F64[Unpack[Ts], N]: raise NotImplementedError


def literal(q: F64[4, 7], r: F64[4], s: F64[2, 4, 7], t: F64[2, 6, 4, 7]) -> None:
    reveal_type(swap(q))  # `*Ts` is empty
    reveal_type(swap(s))  # one axis
    reveal_type(swap(t))  # two axes
    reveal_type(grow(q))
    reveal_type(grow(t))
    reveal_type(last(r))
    reveal_type(last(t))
    reveal_type(mid(q))
    reveal_type(mid(t))


def named(ab: F64[A, B], c: F64[5, 6, A, B], v: F64[B], sq: F64[5, A, A], p: F64[Unpack[Us], A, B]) -> None:
    reveal_type(swap(ab))
    reveal_type(grow(c))
    reveal_type(last(ab))
    reveal_type(pair(ab, v))
    reveal_type(pair(c, v))
    reveal_type(same(sq))
    reveal_type(swap(p))
    reveal_type(last(p))

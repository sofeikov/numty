"""Conflicts behind a `*Ts` are reported on the axes of the argument."""
from typing import TypeVar, TypeVarTuple, Unpack

from numty import F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
A = TypeVar("A", bound=int)
B = TypeVar("B", bound=int)
Ts = TypeVarTuple("Ts")


def pair(x: F64[Unpack[Ts], K, N], y: F64[N]) -> F64[Unpack[Ts], K]: raise NotImplementedError
def same(x: F64[Unpack[Ts], N, N]) -> F64[Unpack[Ts], N]: raise NotImplementedError
def step(x: F64[Unpack[Ts], K, "K+2"]) -> F64[Unpack[Ts], K]: raise NotImplementedError


def f(ab: F64[A, B], c: F64[5, 6, A, B], w: F64[A], q: F64[4, 7], t: F64[2, 6, 4, 7]) -> None:
    pair(ab, w)
    pair(c, w)
    same(ab)
    same(c)
    step(q)
    step(t)

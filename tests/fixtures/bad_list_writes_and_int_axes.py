"""PR 583 review: an `int` axis still has its place in a shared `*Shape` run."""

from typing import TypeVar, TypeVarTuple, Unpack

from numty import F64

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
C = TypeVar("C", bound=int)
Ts = TypeVarTuple("Ts")


def same(x: F64[Unpack[Ts]], y: F64[Unpack[Ts]]) -> None: ...


def f(a: F64[C, int], b: F64[N], d: F64[M, int], e: F64[C, int]) -> None:
    same(a, b)
    same(a, d)
    same(a, e)

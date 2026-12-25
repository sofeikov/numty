"""Unions of tensors that two conditions make: each member of one can meet each member of the other."""
from typing import TypeVar

import torch

from numty.torch import F32

N = TypeVar("N", bound=int)
D = TypeVar("D", bound=int)


def flags(x: F32[D, N], a: bool, b: bool) -> None:
    p = x[0] if a else x
    lo = x if b else x[0]
    reveal_type(p.clamp(lo))
    same = x if a else x[0]
    reveal_type(p.clamp(same))


def two(A: F32[5, 5], b: F32[5], a: bool, c: bool) -> None:
    M = A[1:, 1:] if a else A
    v = b[1:] if c else b
    M[v.argsort()]
    M.clamp(v)
    w = b[1:] if a else b
    M[w.argsort()]
    M.clamp(w)

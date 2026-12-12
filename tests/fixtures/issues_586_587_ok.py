"""Issues #586 and #587: reshape max/min, leading size-1 assignment, shape sequences, valid convolve, pad formulas, unions with sequences, svd/qr min, float array items."""
from typing import TypeVar, reveal_type

import numpy as np

from numty import F64

M = TypeVar("M", bound=int)
N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
L = TypeVar("L", bound=int)
C = TypeVar("C", bound=int)
F = TypeVar("F", bound=int)
T = TypeVar("T", bound=int)


def lfilter_zi_head(a: F64[M], b: F64[N]) -> F64["max(M,N)-1"]:
    return np.zeros(max(len(a), len(b)) - 1)


def min_head(a: F64[M], b: F64[N]) -> F64["min(M,N)"]:
    return np.zeros(min(len(a), len(b)))


def reshape_extreme(a: F64[M], b: F64[N]) -> None:
    zi = lfilter_zi_head(a, b)
    reveal_type(np.reshape(zi, (1, zi.size)))
    reveal_type(zi.reshape(1, zi.size))
    reveal_type(zi.reshape(1, zi.shape[0]))
    reveal_type(zi.reshape(1, len(zi)))
    w = np.arange(max(len(a), len(b)))
    reveal_type(np.reshape(w, (1, w.size)))
    mn = min_head(a, b)
    reveal_type(np.reshape(mn, (1, mn.size)))


def assign_leading_ones(y: F64[N, M], v: F64[1, M], i: int) -> None:
    y[i] = v
    y[i, :] = v


def shape_slice_plus_size(Z: F64[C, F, T], n: int) -> None:
    reveal_type(np.zeros(list(Z.shape[:-2]) + [n]))
    reveal_type(np.zeros([*Z.shape[:-2], n]))
    reveal_type(np.zeros(Z.shape[:-2] + (n,)))
    reveal_type(np.zeros([Z.shape[0], 4]))
    s = Z.shape[:-2] + (n,)
    reveal_type(np.zeros(s))


def valid_convolve(x: F64[N], w: F64[L]) -> F64["max(N,L)-min(N,L)+1"]:
    reveal_type(np.correlate(x, w))
    reveal_type(np.convolve(x, w, mode="same"))
    return np.convolve(x, w, mode="valid")


def pad_formulas(b: F64[N], a: F64[M]) -> F64["max(M,N)"]:
    reveal_type(np.pad(b, (0, a.shape[0] + 1)))
    reveal_type(np.pad(b, (0, a.shape[0] - b.shape[0])))
    reveal_type(np.pad(b, (0, max(a.shape[0], b.shape[0]) - b.shape[0])))
    return np.pad(b, (0, max(a.shape[0], b.shape[0]) - b.shape[0]))


def asarray_union_seq(a: F64[K] | list[float], c: F64[3] | tuple[float, ...]) -> None:
    reveal_type(np.asarray(a))
    reveal_type(np.asarray(c))


def svd_qr_min(x: F64[M, N]) -> tuple[F64["min(M,N)"], F64[M, "min(M,N)"], F64[M, "min(M,N)"]]:
    s = np.linalg.svd(x, compute_uv=False)
    q, _ = np.linalg.qr(x)
    u, _, _ = np.linalg.svd(x, full_matrices=False)
    return s, q, u


def array_float_items(z: float) -> None:
    reveal_type(np.array([z, z]))
    reveal_type(np.array([z, 0.0]))
    reveal_type(np.array([-1.0]))


if __name__ == "__main__":
    a = np.ones(4)
    b = np.ones(3)
    reshape_extreme(a, b)
    y = np.zeros((4, 3))
    y[0] = np.ones((1, 3))
    y[1] = np.ones((1, 1, 3))
    np.copyto(y[2], np.ones((1, 3)))
    assign_leading_ones(y, np.ones((1, 3)), 3)
    print(y.shape)
    shape_slice_plus_size(np.zeros((2, 3, 4)), 5)
    print(valid_convolve(np.ones(5), np.ones(3)).shape)
    print(pad_formulas(b, a).shape)
    asarray_union_seq([1.0, 2.0], (1.0, 2.0))
    s, q, u = svd_qr_min(np.ones((4, 3)))
    print(s.shape, q.shape, u.shape)
    print(np.array([1, 1]).dtype, np.array([1, 0.0]).dtype)

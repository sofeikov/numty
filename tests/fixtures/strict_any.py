"""--disallow-any-expr and --disallow-any-explicit: a head and the shape of a result hold no Any."""
import numpy as np

from numty import F64


def lin(x: F64["n d"], w: F64["d k"]) -> F64["n k"]:
    return x @ w


def step(x: F64["n d"], g: F64["n d"]) -> F64["n d"]:
    return x - g * 2.0


def fixed(x: F64[3], y: F64["n 3"]) -> F64["n 3"]:
    y -= x
    u, s, v = np.linalg.svd(np.zeros((3, 3)))
    g, h = np.meshgrid(x, x)
    return (y - x) @ (u * s) @ v @ (g + h)


def swapped(x: F64["n d"], w: F64["d k"]) -> F64["n k"]:
    return w @ x


for n in (2, 4):
    q = np.ones((n, 3))
    print(lin(q, q.T).shape, step(q, q).shape, fixed(np.ones(3), q).shape)

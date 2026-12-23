import numpy as np
from numty.array_api import F64, I64, Namespace


def standardize(xp: Namespace, x: F64["n k"]) -> F64["n k"]:
    return (x - xp.mean(x, axis=0)) / xp.std(x, axis=0)


def rates(xp: Namespace, counts: I64["n k"]) -> F64["n k"]:
    first = counts[0]  # NumPy takes a partial key
    share = counts / counts[0, :]  # NumPy makes integers float64
    return xp.dot(share, share)  # NumPy has a dot


scaled = standardize(np, np.zeros((100, 4)))
reveal_type(scaled)
standardize(np, np.zeros(100))

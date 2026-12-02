"""A reduction of a reshape the plugin reported: one error, no crash."""
import numpy as np
from numty import F64, N


def f(a: F64[N]) -> None:
    np.reshape(a, (2, -1, a.shape[-1])).sum(axis=0)  # line 7
    np.reshape(a, (2, -1, a.shape[-1])) + a  # line 8

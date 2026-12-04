"""np.linalg reports come alone, under the function's own name."""
from typing import Any, TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)


def factor(v: F64[N]) -> None:
    np.linalg.inv(v)  # E: inv, not svd; no [type-var]
    np.linalg.cholesky(v)  # E: cholesky, not svd; no [type-var]
    np.linalg.eigvals(v)  # E: eigvals, not svd; no [arg-type]
    np.linalg.eigh(v)  # E: eigh, not svd; no [arg-type]
    np.linalg.det(v)  # E: no [arg-type]
    np.linalg.svd(v)  # E: no [arg-type]
    np.linalg.pinv(v)  # E: no [type-var]
    np.diagonal(v)  # E: no [arg-type]


if __name__ == "__main__":
    a: Any = np.ones(3)
    for f in (np.linalg.inv, np.linalg.cholesky, np.linalg.eigvals, np.linalg.eigh, np.linalg.det, np.linalg.svd, np.linalg.pinv):
        try:
            f(a)
        except np.linalg.LinAlgError:
            print("LinAlgError")
    try:
        np.diagonal(a)
    except ValueError:
        print("ValueError")

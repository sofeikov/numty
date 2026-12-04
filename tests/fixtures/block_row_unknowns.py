"""np.block rows of unknown heights are two sizes, not one counted twice (issue 405)."""

import numpy as np

from numty import F64


def lft(D: F64["p m"], E: F64["m p"], ny: int, nu: int) -> None:
    D22 = D[:ny, :nu]
    E11 = E[:nu, :ny]
    reveal_type(np.block([[np.eye(ny), -D22], [-E11, np.eye(nu)]]))
    reveal_type(np.vstack([np.hstack([np.eye(ny), -D22]), np.hstack([-E11, np.eye(nu)])]))
    reveal_type(np.block([[np.zeros((ny, 3)), np.zeros((ny, 3))], [np.zeros((nu, 3)), np.zeros((nu, 3))]]))

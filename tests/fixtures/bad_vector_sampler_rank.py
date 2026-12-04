"""dirichlet and multinomial report a vector argument of a rank numpy refuses."""
from typing import Any

import numpy as np


def vectors(n: int) -> None:
    g = np.random.default_rng(0)
    r = np.random.RandomState(0)
    g.dirichlet(np.ones(()))  # E: 0-d alpha
    r.dirichlet(np.ones((2, 3)))  # E: 2-D alpha
    g.multinomial(3, np.ones(()))  # E: 0-d pvals
    g.multinomial(3, np.ones((2, 0)))  # E: an empty last axis
    r.multinomial(3, np.ones((2, 3)))  # E: RandomState takes 1-D pvals only
    np.random.multinomial(3, np.ones(()))  # E: the module function too
    g.dirichlet(np.ones(3))
    g.multinomial(3, np.ones((2, 3)))
    r.multinomial(3, np.ones(0))


if __name__ == "__main__":
    g = np.random.default_rng(0)
    r = np.random.RandomState(0)
    shapes: Any = [(), (2, 3), (), (2, 0), (2, 3), ()]
    calls: Any = [g.dirichlet, r.dirichlet, g.multinomial, g.multinomial, r.multinomial, np.random.multinomial]
    for call, shape in zip(calls, shapes):
        try:
            call(np.ones(shape)) if call in (g.dirichlet, r.dirichlet) else call(3, np.ones(shape))
        except (TypeError, ValueError) as e:
            print(type(e).__name__)
    print(g.multinomial(3, np.ones((2, 3)) / 3).shape, r.multinomial(3, np.ones(0)).shape)

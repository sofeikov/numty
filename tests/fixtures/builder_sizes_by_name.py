"""eye, identity and tri with their first size given by name."""
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from typing import reveal_type
else:
    def reveal_type(x):
        print(x.shape)

reveal_type(np.eye(N=3, M=4))
reveal_type(np.eye(N=3))
reveal_type(np.tri(N=3, M=4))
reveal_type(np.identity(n=3))

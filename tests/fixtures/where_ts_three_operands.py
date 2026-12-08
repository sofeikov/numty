"""np.where of three operands over one `*Ts` that disagree before it."""
from typing import Literal

from typing_extensions import TypeVarTuple, Unpack

import numpy as np

from numty import FlexArray

Ts = TypeVarTuple("Ts")


def f(
    a: FlexArray[tuple[Literal[2], Unpack[Ts], Literal[3]], np.dtype[np.float64]],  # type: ignore[type-var]
    b: FlexArray[tuple[Literal[5], Unpack[Ts], Literal[3]], np.dtype[np.float64]],  # type: ignore[type-var]
) -> None:
    np.where(a > 0, b, a)  # E: 2 vs 5

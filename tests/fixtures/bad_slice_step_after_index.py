"""An integer out of range before a slice of step 0: numpy raises IndexError for the integer first."""
import numpy as np


def f() -> None:
    np.zeros((2, 3))[5, ::0]

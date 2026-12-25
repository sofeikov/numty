"""Reshapes to sizes with a floor division whose count is the count of no input but an empty one."""
from typing import TypeVar

import numpy as np

from numty import F64

B = TypeVar("B", bound=int)
D = TypeVar("D", bound=int)
H = TypeVar("H", bound=int)


def same_half(x: F64["D//2", 3]) -> None:
    d, _ = x.shape
    x.reshape(d, 2)


def halves_of_quarters(x: F64[B, D]) -> None:
    b, d = x.shape
    x.reshape(b, 2, d // 4)


def twice_the_pairs(x: F64[B, D]) -> None:
    b, d = x.shape
    np.reshape(x, (b, 2 * (d // 2), 2))


def spectrum(x: F64["B 3 H//2 H//2+1"]) -> None:
    b, _, h, w = x.shape
    x.reshape(b, h, w)


def spectrum_in_one(x: F64["B 3 H//2 H//2+1"]) -> None:
    b, _, h, w = x.shape
    x.reshape(b, 4, h * w)


def next_to_a_sum(x: F64["B//2 D+1 3"]) -> None:
    b, d, _ = x.shape
    x.reshape(b, d, 4)


def odd_and_even(x: F64["3 D//2"]) -> None:
    _, d = x.shape
    x.reshape(d + 1)


def longest(x: F64["B D//2 3"], y: F64[H]) -> None:
    b, d, _ = x.shape
    x.reshape(max(b, len(y)), 4, d, b)


if __name__ == "__main__":
    raised = calls = 0
    for d in range(2, 40):
        half = np.zeros((3, 3, d // 2, d // 2 + 1))
        for call in (
            lambda: same_half(np.zeros((d // 2, 3))), lambda: halves_of_quarters(np.zeros((3, d))),
            lambda: twice_the_pairs(np.zeros((3, d))), lambda: spectrum(half), lambda: spectrum_in_one(half),
            lambda: next_to_a_sum(np.zeros((d // 2, d + 1, 3))), lambda: odd_and_even(np.zeros((3, d // 2))),
        ):
            calls += 1
            try:
                call()
            except ValueError:
                raised += 1
    print(raised, "of", calls, "raise")

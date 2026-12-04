"""Builders and samplers report a negative size: numpy refuses it."""
from typing import Any

import numpy as np


def build(rng: np.random.Generator) -> None:
    np.zeros(-1)  # E: negative
    np.ones((2, -1))  # E: negative
    np.empty((3, -2))  # E: negative
    np.full((-1,), 0.0)  # E: negative
    np.zeros_like(np.ones(3), shape=(-1, 2))  # E: negative
    rng.normal(size=(-1, 2))  # E: negative
    rng.integers(0, 5, size=-1)  # E: negative
    reveal_type(np.zeros((0, 2)))


if __name__ == "__main__":
    g = np.random.default_rng(0)
    neg: Any = -1
    calls = (
        lambda: np.zeros(neg),
        lambda: np.ones((2, neg)),
        lambda: np.empty((3, neg)),
        lambda: np.full((neg,), 0.0),
        lambda: np.zeros_like(np.ones(3), shape=(neg, 2)),
        lambda: g.normal(size=(neg, 2)),
        lambda: g.integers(0, 5, size=neg),
    )
    for call in calls:
        try:
            call()
        except ValueError:
            print("ValueError")

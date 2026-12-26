"""`bmm` of two batch sizes with two names: torch refuses them unless they are equal, so the result has either."""
from typing import TYPE_CHECKING, TypeVar

import torch

from numty.torch import F32

b = TypeVar("b", bound=int)


def products(x: F32["b t d"], w: F32["c d k"]) -> F32["b t k"]:
    return x.bmm(w)


def three(x: F32["b t d"], w: F32["3 d k"]) -> F32["3 t k"]:
    return torch.bmm(x, w)


def wrong_batch(x: F32["b t d"], w: F32["c d k"]) -> F32["c t k"]:
    return torch.bmm(x, w)


def broadcast(x: F32["b t d"], w: F32["c d k"]) -> F32["b t k"]:
    return torch.matmul(x, w)


if TYPE_CHECKING:
    def of_masks(x: F32["b t d"], w: F32["c d k"], q: F32[b]) -> None:
        reveal_type(torch.bmm(x[q > 0], w))
        kept = x[q > 0]
        reveal_type(torch.bmm(kept, kept.mT))


if __name__ == "__main__":
    print(products(torch.zeros(3, 2, 4), torch.zeros(3, 4, 5)).shape)
    print(broadcast(torch.zeros(1, 2, 4), torch.zeros(3, 4, 5)).shape)
    try:
        products(torch.zeros(1, 2, 4), torch.zeros(3, 4, 5))
    except RuntimeError as error:
        print(type(error).__name__)

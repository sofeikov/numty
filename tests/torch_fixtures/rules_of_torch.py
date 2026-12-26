"""Calls that torch reads in another way than NumPy or its own stubs."""
import torch
from torch import nn

from numty.torch import F32, U8

# 1. `bmm` does not broadcast the batch sizes.
a = torch.zeros(2, 3, 4)
print(torch.bmm(a, torch.zeros(2, 4, 5)).shape, a[:1].bmm(torch.zeros(1, 4, 5)).shape)

# 2. A uint8 index is a mask, and a mask of no axes gives 0 or 1 entries.
image = torch.arange(20.0).view(4, 5)
bright = image > 7
print((image[torch.ones(4, 5, dtype=torch.bool)] - torch.zeros(20)).shape)
first = image[0]
kept = first[first[0] > 5]
print(kept.shape, first[first[0] < 5].shape, first[True].shape, image[torch.zeros(3, dtype=torch.int32)].shape)


def masked(x: F32["b t"], m: U8["b t"]) -> int:
    return x[m].numel()


# 3. `ceil_mode` keeps a window that is larger than the input.
print(nn.MaxPool2d(2, ceil_mode=True)(torch.zeros(1, 3, 1, 5)).shape)
print(nn.AvgPool1d(3, 2, ceil_mode=True)(torch.zeros(1, 3, 2)).shape)

# 4. torch reads `axis` as `dim`.
left, right = torch.zeros(2, 3), torch.zeros(2, 4)
wide = torch.cat([left, right], axis=1)  # type: ignore[call-arg]
print((wide + torch.zeros(7)).shape, torch.stack([left, left], axis=1).shape)  # type: ignore[call-arg]


# 5. A module takes keyword arguments and hands them to `forward`.
class Scores(nn.Module):
    def forward(self, x: F32["b d"], keys: F32["k d"], *, scale: float = 1.0) -> F32["b k"]:
        return x @ keys.T * scale


scores = Scores()
query, keys = torch.zeros(3, 4), torch.zeros(5, 4)
print(scores(query, keys, scale=2.0).shape, scores(keys=keys, x=query).shape)
print(nn.CrossEntropyLoss()(input=query, target=torch.zeros(3, dtype=torch.long)).shape)
print(nn.Linear(4, 2)(input=query).shape)


def types(m: U8["b t"], x: F32["b t"], y: F32["1 t k"], z: F32["b t t"]) -> None:
    reveal_type(torch.bmm(a, torch.zeros(2, 4, 5)))
    reveal_type(torch.bmm(z, y))
    reveal_type(x[m])
    reveal_type(kept)
    reveal_type(image[first[0] > 5, torch.tensor([0, 1])])
    reveal_type(nn.MaxPool2d(2, ceil_mode=True)(torch.zeros(1, 3, 1, 5)))
    reveal_type(wide)
    reveal_type(scores(query, keys=keys, scale=2.0))
    reveal_type(nn.Linear(4, 2)(input=query))


def refused(m: U8["3 5"]) -> None:
    torch.bmm(a, torch.zeros(1, 4, 5))
    a.bmm(torch.zeros(2, 5, 4))
    image[m]
    nn.MaxPool2d(4, 2, ceil_mode=True)(torch.zeros(1, 3, 2, 2))
    nn.MaxPool2d(2)(torch.zeros(1, 3, 1, 5))
    torch.cat([left, right], dim=0)
    scores(query, keys=torch.zeros(5, 3))
    scores(query, keys, scael=2.0)
    nn.Linear(4, 2)(input=torch.zeros(3, 5))

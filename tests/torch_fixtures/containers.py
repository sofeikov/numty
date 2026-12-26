"""Tensors and layers held in a list or a dict, and read from it."""
from collections import deque

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from numty.torch import F32, I64

# 1. A list or dict variable given to torch: `list` is invariant, and numty's tensor is a subclass.
rows = [torch.zeros(4), torch.ones(4)]
print(torch.stack(rows).shape, torch.cat(rows).shape, torch.cat(tensors=rows[1:]).shape, pad_sequence(rows).shape)
steps = []
for step in range(3):
    steps.append(torch.zeros(2, 3) + step)
print(torch.cat(steps, dim=1).shape, torch.stack(tuple(steps)).shape)
weights = {"weight": torch.zeros(4, 3)}
print(torch.func.functional_call(nn.Linear(3, 4, bias=False), weights, torch.zeros(3)).shape)


def doubled(x: F32["n m"]) -> F32["n m"]:
    parts = []
    for row in x:
        parts.append(row * 2)
    return torch.stack(parts)


# 2. Tensors of several dtypes and ranks: what they do not share is unknown.
def score(x: F32["n m"], y: I64["n 1"]) -> F32["n 1"]:
    return x.sum(1, keepdim=True)


def total(tensors: dict[str, torch.Tensor]) -> int:
    return len(tensors)


batch = {"x": torch.zeros(2, 5), "y": torch.zeros(2, 1, dtype=torch.long), "z": torch.zeros(2)}
print(doubled(batch["x"]).shape, score(batch["x"], batch["y"]).shape, batch["z"].sum().shape, total(batch))
for name, tensor in batch.items():
    print(name, tensor.mean(0, dtype=torch.float64).shape)
for i, tensor in enumerate([torch.zeros(3), torch.zeros(3, dtype=torch.float64)]):
    print(i, tensor.sum().dtype)

# 3. Layers of several sizes.
layers = [nn.Linear(8, 16), nn.Linear(16, 4)]
convs = [nn.Conv2d(3, 8, 3, padding="same"), nn.Conv2d(3, 8, 1)]
heads = {"a": nn.Linear(4, 3), "b": nn.Linear(4, 5)}
print(layers[0](torch.zeros(2, 8)).shape, convs[1](torch.zeros(1, 3, 6, 6)).shape, heads["b"](torch.zeros(2, 4)).shape)


def count(items: list[nn.Linear]) -> int:
    return len(items)


print(count(layers), count([nn.Linear(2, 2)]))


class Report:
    def count(self, items: list[nn.Linear]) -> int:
        return len(items)


print(Report().count(layers))


def types() -> None:
    reveal_type(torch.stack(rows))
    reveal_type(torch.cat(steps, dim=1))
    reveal_type(batch["x"])
    reveal_type([torch.zeros(3), torch.zeros(3, dtype=torch.float64)][0])
    reveal_type(layers[0](torch.zeros(2, 8)))
    reveal_type(convs[1](torch.zeros(1, 3, 6, 6)))
    reveal_type(heads["b"].weight)


def refused(numbers: list[int]) -> None:
    torch.stack(deque(rows))
    torch.stack(numbers)
    torch.cat((torch.zeros(2, 3), torch.zeros(2, 4)))
    heads["b"](torch.zeros(2, 5))
    count(convs)
    rows[0] + torch.zeros(3)
    Report().count(convs)


def through_all(x: F32["n 8"]) -> F32["n 5"]:
    """The plain class on the first value: `h` has no shape after the loop, where mypy keeps a shape it found."""
    h: torch.Tensor = x
    for layer in layers:
        h = torch.relu(layer(h))
    return heads["b"](h)


print(through_all(torch.zeros(2, 8)).shape)

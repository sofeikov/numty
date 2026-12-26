"""`isinstance` with a subclass of the user on what a torch function given to another function returns."""
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import TypeVar

import torch

A = TypeVar("A")
B = TypeVar("B")


class Mask(torch.Tensor):
    kind = "mask"


def each(f: Callable[[A], B], x: A) -> B:
    return f(x)


x = torch.ones(2)
found = [t.kind for t in map(torch.tanh, [x, x.as_subclass(Mask)]) if isinstance(t, Mask)]
one = each(torch.tanh, x.as_subclass(Mask))
if isinstance(one, Mask):
    found.append(one.kind)
with ThreadPoolExecutor() as pool:
    queued = pool.submit(torch.tanh, x.as_subclass(Mask)).result()
    if isinstance(queued, Mask):
        found.append(queued.kind)
held = partial(torch.tanh)(x.as_subclass(Mask))
if isinstance(held, Mask):
    found.append(held.kind)
print(found)
for t in map(torch.tanh, [x]):
    print(t.shape)
    t.kind if len(found) == 9 else None  # an error: no `kind` in a plain tensor

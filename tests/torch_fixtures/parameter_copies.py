"""A copy of an `nn.Parameter` is a tensor, and a method that works in place returns the parameter."""
import torch
from torch import nn

from numty.torch import F32

net = nn.Linear(4, 2)
average = {name: p.detach().clone() for name, p in net.named_parameters()}
for name, p in net.named_parameters():
    average[name] = 0.9 * average[name] + 0.1 * p
steps = [p.clone() for p in net.parameters()]
for i, p in enumerate(net.parameters()):
    steps[i] = p - steps[i]
best = [p.detach().cpu() for p in net.parameters()]
best = [b * 0.5 for b in best]


def halved(p: nn.Parameter) -> torch.Tensor:
    q = p.detach()
    q = q * 2
    r = nn.Identity()(p).contiguous()
    r = r / 4
    return q * r


def frozen(p: nn.Parameter) -> nn.Parameter:
    p = p.requires_grad_(False)
    p *= 2
    return p.zero_()


w = nn.Parameter(torch.ones(3, 4))
print(type(w.detach()).__name__, type(w.clone()).__name__, type(torch.relu(w)).__name__, type(frozen(w)).__name__)
print({name: tuple(a.shape) for name, a in average.items()}, len(steps), len(best), halved(w).shape)


def types() -> None:
    reveal_type(w.clone())
    reveal_type(torch.relu(w))
    reveal_type(w.requires_grad_())
    reveal_type(w.tril())
    wrong: F32[3, 5] = w.detach()

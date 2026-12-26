"""A tensor that `isinstance` finds to be an `nn.Parameter`, given where `nn.Parameter` is declared."""
import torch
from torch import Tensor, nn

from numty.torch import F32


def as_parameter(w: torch.Tensor) -> nn.Parameter:
    if isinstance(w, nn.Parameter):
        return w
    return nn.Parameter(w)


class Scale(nn.Module):
    def __init__(self, w: torch.Tensor) -> None:
        super().__init__()
        self.w: nn.Parameter = w if isinstance(w, nn.Parameter) else nn.Parameter(w)


def picked(ts: list[Tensor]) -> list[nn.Parameter]:
    ps: list[nn.Parameter] = []
    for t in ts:
        if isinstance(t, nn.Parameter):
            ps.append(t)
    return ps + [t for t in ts if isinstance(t, (nn.Parameter, nn.Module)) and t.requires_grad]


def named(d: dict[str, Tensor]) -> dict[str, nn.Parameter]:
    return {k: v for k, v in d.items() if isinstance(v, nn.Parameter)}


def weight(m: nn.Linear) -> nn.Parameter:
    w = m.weight
    assert isinstance(w, nn.Parameter)
    return w


def sized(w: F32[3]) -> nn.Parameter:
    assert isinstance(w, nn.Parameter)
    same: F32[3] = w
    other: F32[4] = w  # E: assignment
    return w


def not_tested(w: Tensor, p: F32[3]) -> nn.Parameter:
    if len(w) == 3:
        return p  # E: return-value
    return w  # E: return-value


p = nn.Parameter(torch.ones(3))
assert as_parameter(p) is p and as_parameter(torch.ones(2)).shape == (2,)
assert Scale(p).w is p and sized(p) is p
print(len(picked([p, torch.ones(2)])), list(named({"p": p, "q": torch.ones(2)})), weight(nn.Linear(3, 4)).shape)

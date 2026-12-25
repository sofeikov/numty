"""`dataclasses.replace` that gives every array of a size may change the size, and one that keeps an array may not."""
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Generic, Self, TypeVar

import numpy as np

from numty import F64, Bool, N

if TYPE_CHECKING:
    from typing import reveal_type
else:
    def reveal_type(x):
        print(np.shape(x))
        return x

D = TypeVar("D", bound=int)


@dataclass(frozen=True)
class Data(Generic[N, D]):
    x: F64[N, D]
    y: F64[N]
    name: str = ""
    w: F64[N] | None = None

    def keep(self, mask: Bool[N]) -> "Data[Any, D]":
        return replace(self, x=self.x[mask], y=self.y[mask])

    def half(self) -> Self:
        return replace(self, x=self.x[: len(self.x) // 2], y=self.y[: len(self.y) // 2])

    def scaled(self) -> "Data[N, D]":
        return replace(self, x=self.x / self.x.std(axis=0), name="scaled")

    def lost(self, mask: Bool[N]) -> "Data[Any, D]":
        return replace(self, x=self.x[mask])  # E: arg-type

    def turned(self) -> "Data[Any, Any]":
        return replace(self, x=self.x.T, y=self.y)  # E: arg-type


@dataclass
class Path(Generic[N]):
    x: F64[N]
    steps: F64["N-1"]
    length: float = field(init=False, default=0.0)


d = Data(np.ones((4, 3)), np.arange(4.0), "a")
print(d.keep(d.y > 1).x.shape, d.half().y.shape, d.scaled().x.shape)
d = replace(d, x=d.x[:2], y=d.y[:2])
wide = replace(Data(np.ones((4, 3)), np.ones(4)), x=np.ones((4, 5)))
reveal_type(wide.x)
reveal_type(replace(d, x=d.x * 2).x)
path = Path(np.ones(4), np.ones(3))
path = replace(path, x=np.ones(6), steps=np.ones(5))
path = replace(path, x=path.x[path.x > 0], steps=np.diff(path.x[path.x > 0]))
rest: dict[str, Any] = {"y": np.ones(7)}
print(d.y.shape, path.steps.shape, replace(d, x=np.ones((7, 3)), **rest).y.shape)
replace(d, x=np.ones((2, 3)), y=np.ones(5))  # E: arg-type
replace(d, x=np.ones((9, 3)))  # E: arg-type
replace(d, x=np.ones(4), y=np.ones(4))  # E: arg-type
replace(path, x=np.ones(6), steps=np.ones(6))  # E: arg-type

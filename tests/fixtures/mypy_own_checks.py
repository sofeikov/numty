"""Checks of mypy itself that stay with the plugin: `dataclasses.replace`, an enum's member, a typed dict."""
import enum
from dataclasses import dataclass, replace
from functools import singledispatch
from typing import TYPE_CHECKING, Generic, TypedDict, TypeVar

import numpy as np

from numty import F64

if TYPE_CHECKING:
    from typing import reveal_type
else:
    def reveal_type(x):
        print(np.shape(x))
        return x

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)


@dataclass
class Path(Generic[N]):
    x: F64[N]
    steps: F64["N-1"]
    name: str = ""


@dataclass
class Closed(Path[M]):
    ends: F64["M+1"] | None = None


class Size(enum.Enum):
    H = 4
    W = 5


class Level(enum.IntEnum):
    LOW = 2


def scaled(p: Path[M]) -> Path[M]:
    return replace(p, x=p.x * 2, steps=p.steps * 2, name="scaled")


def same_name(p: Path[N], s: Closed[N]) -> None:
    replace(p, steps=p.x[1:])
    replace(s, x=s.x * 2, steps=s.x[1:], ends=np.append(s.x, 0.0))
    replace(s, steps=s.x)  # E: arg-type


def either(p: Path[N] | Closed[N]) -> None:
    replace(p, name="either")


def grown(p: Path[M], w: F64[N]) -> None:
    replace(p, x=np.append(p.x, 0.0))  # E: arg-type
    replace(p, x=w)  # E: arg-type
    replace(p, steps=p.x)  # E: arg-type


path = Path(np.ones(3), np.ones(2))
reveal_type(scaled(path).steps)
reveal_type(replace(path, x=np.zeros(3), steps=np.zeros(2)).x)
same_name(path, Closed(np.ones(3), np.ones(2)))
either(path)
grown(path, np.ones(5))
replace(path, steps=np.ones(3))  # E: arg-type
replace(path, name=1)  # E: arg-type
try:
    replace(path, nme="a")  # E: call-arg
except TypeError:
    print("TypeError")

reveal_type(np.zeros((Size.H.value, Level.LOW)))
text: str = Size.W.value  # E: assignment


@singledispatch
def count(x: object) -> int:
    return 1


@count.register
def _(x: str) -> int:
    return len(x)


class Item(TypedDict):
    n: int


item: Item = {"n": 1}
item.setdefault("n", "a")  # E: typeddict-item
print(count("abc"), count(1), item)

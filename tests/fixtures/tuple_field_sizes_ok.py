"""A generic named tuple or typed dict with a formula in the size of a field."""
from typing import TYPE_CHECKING, Any, Generic, Literal, NamedTuple, TypedDict, TypeVar

import numpy as np

from numty import F64

if TYPE_CHECKING:
    from typing import reveal_type
else:
    def reveal_type(x):
        print(np.shape(x))
        return x

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


class Row(NamedTuple, Generic[N]):
    a: F64[N]
    b: F64["N-1"]


class Table(NamedTuple, Generic[N]):
    first: Row[N]
    rest: list[Row[N]]


class Fields(TypedDict, Generic[N]):
    a: F64[N]
    b: F64["N-1"]


def unpacked(r: Row[K], w: F64[K]) -> F64["K-1"]:
    a, b = r
    a + w
    b + w[1:]
    r[1] + w[1:]
    reveal_type(b)
    reveal_type(r[1])
    reveal_type(r.b)
    match r:
        case (_, last):
            last + w[1:]
    return r.b


def of_the_same_name(r: Row[N], w: F64[N]) -> None:
    reveal_type(r[1])
    r[1] + w[1:]


def nested(t: Table[K], w: F64[K]) -> None:
    first, rest = t
    first[1] + w[1:]
    rest[0][1] + w[1:]
    reveal_type(first.b)


def item(t: Fields[K], w: F64[K]) -> None:
    t["b"] + w[1:]
    reveal_type(t["b"])


def passed(x: F64[K]) -> Row[K]:
    row = Row(x, x[1:])
    reveal_type(unpacked(row, x))
    of_the_same_name(row, x)
    five: Row[Literal[5]] = Row(np.ones(5), np.ones(4))
    unpacked(five, np.ones(5))
    list(map(first_of, [row, row]))
    return Row(x, x[1:])


def first_of(r: Row[K]) -> F64[K]:
    return r.a


b = np.arange(5.0)
passed(b)
nested(Table(Row(b, b[1:]), [Row(b, b[1:])]), b)
fields: Any = {"a": b, "b": b[1:]}
item(fields, b)

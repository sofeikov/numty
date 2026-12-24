"""Sizes that fit on each axis alone and on no assignment at once.

`(N, N+2)` broadcasts with `(2, 2)` on either axis for some `N`, and for
no `N` on both. shaperules refuses the call, and its refusal has no axis
and no sizes, because no single axis is wrong. The message here names
the axes that conflict, with the sizes that meet on each.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from mypy.types import Type, UnpackType
from shaperules import Refused, Run

from ._guards import _asked
from ._types import _dim_eq, _dim_str

Question = tuple[Callable[..., Any], tuple[Any, ...]]
"""A rule and its arguments."""


def _conflict(columns: Sequence[tuple[str, Sequence[int | Type]]], question: Callable[[list[int]], Question]) -> str:
    """The sizes that never fit at once, ``N vs 2 at trailing axis 1 and N+2 vs 2 at trailing axis 0``, in words.

    An axis is left out where the others alone are refused too, so
    `(N, N+2, K)` against `(2, 2, M)` says nothing of K and M.

    Args:
        columns: For each axis that has to fit, its place as the message
            says it and the sizes that meet there.
        question: The rule's question about some of the columns, by index.
    """
    kept = [i for i, (_, sizes) in enumerate(columns) if len(_different(sizes)) > 1]
    for i in list(kept):
        rest = [j for j in kept if j != i]
        if rest and _refused(question(rest)):
            kept = rest
    if not kept or not _refused(question(kept)):
        # An axis that is left out rules the sizes out: `N-6` is no size below N = 6.
        return "no sizes fit every axis at once"
    said = [f"{' vs '.join(map(_dim_str, _different(columns[i][1])))} {columns[i][0]}".rstrip() for i in kept]
    listing = said[0] if len(said) == 1 else f"{', '.join(said[:-1])} and {said[-1]}"
    rule, args = question(kept)
    by_test = "" if isinstance(rule(*args), Refused) else " given the size test above"
    return f"{listing} never fit at once{by_test}"


def _refused(asked: Question) -> bool:
    rule, args = asked
    return isinstance(_asked(rule, *args), Refused)


def _different(sizes: Sequence[int | Type]) -> list[int | Type]:
    """The sizes that meet on an axis, each once."""
    out: list[int | Type] = []
    for size in sizes:
        if not any(_dim_eq(size, seen) for seen in out):
            out.append(size)
    return out


def _broadcast_conflict(
    rule: Callable[..., Any], shapes: Sequence[Sequence[int | Type]], asked: Sequence[Sequence[Any]]
) -> str:
    """`_conflict` for shapes read from the last axis.

    Args:
        rule: ``broadcast``, or ``broadcast_to`` for a source and its target.
        shapes: The shapes as the message writes their sizes.
        asked: The same shapes as the rule takes them.
    """
    if any(isinstance(size, UnpackType) for shape in shapes for size in shape):
        return "no sizes fit every axis at once"
    axes = range(max(map(len, shapes)) - 1, -1, -1)
    columns = [(f"at trailing axis {k}", [shape[-k - 1] for shape in shapes if len(shape) > k]) for k in axes]

    def question(kept: list[int]) -> Question:
        backs = [axes[i] for i in kept]
        return rule, tuple(tuple(shape[-k - 1] if len(shape) > k else 1 for k in backs) for shape in asked)

    return _conflict(columns, question)


def _join_conflict(
    rule: Callable[..., Any], shapes: Sequence[Sequence[int | Type]], asked: Sequence[Sequence[Any]], joined: int | None
) -> str:
    """`_conflict` for the items of a ``concatenate`` or a ``stack``, `joined` the axis they may differ on."""
    if any(isinstance(size, Run) for shape in asked for size in shape):
        return "no sizes fit every axis at once"
    axes = [i for i in range(len(shapes[0])) if i != joined]
    columns = [(f"at axis {i}", [shape[i] for shape in shapes]) for i in axes]

    def question(kept: list[int]) -> Question:
        items = [tuple(shape[axes[i]] for i in kept) for shape in asked]
        return (rule, (items,)) if joined is None else (rule, ([(*item, 1) for item in items], -1))

    return _conflict(columns, question)


def _summed_conflict(
    rule: Callable[..., Any], shapes: Sequence[Sequence[int | Type]], asked: Sequence[Sequence[Any]], axes: Any
) -> str:
    """`_conflict` for the pairs of axes a ``tensordot`` sums over."""
    if any(isinstance(size, UnpackType) for shape in shapes for size in shape):
        return "no sizes fit every summed axis at once"
    (a, b), (left, right) = shapes, asked
    if isinstance(axes, int):
        pairs = list(zip(range(len(a) - axes, len(a)), range(axes)))
    else:
        ours, theirs = ((own,) if isinstance(own, int) else tuple(own) for own in axes)
        pairs = [(i % len(a), j % len(b)) for i, j in zip(ours, theirs)]
    columns = [("", [a[i], b[j]]) for i, j in pairs]

    def question(kept: list[int]) -> Question:
        chosen = [pairs[i] for i in kept]
        return rule, (tuple(left[i] for i, _ in chosen), tuple(right[j] for _, j in chosen), len(chosen))

    return _conflict(columns, question)

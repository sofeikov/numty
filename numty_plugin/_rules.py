"""numty's shapes into a shaperules rule, and the rule's answer back.

The rules that drop, keep, add or reorder axes are shaperules':
`reduce_shape` (argmax and argmin by their names too), `squeeze`,
`expand_dims`, `transpose`, `swapaxes`, `moveaxis`. They are the same rules other clients use, each
checked against NumPy. Which reduction accepts `axis=0` on an array with
no axes, which one needs an element, what counts as a repeated axis: none
of that is decided in the plugin.

This module is the carrier. The plugin keeps what is its own: reading a
shape and an axis out of mypy's types, the wording of an error and its
code, and what to do when a rule has no certain answer.

A `*Ts` in a shape goes into a rule as a run of axes (`_run`): one run
per TypeVarTuple, so `(*Ts, K)` and `(*Ts, 1)` line up axis by axis, and
the rule's answer holds for every length of the batch.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import shaperules as _shaperules
from mypy.types import TypeVarTupleType, UnpackType, get_proper_type
from shaperules import Doubt, Known, Refusal, Refused, Run, Unknown  # noqa: F401 (Doubt: for the solvers)
from shaperules.dims import normalize as _normalize

from shaperules import AnyDim, Dim, Form, Outcome, Shape  # noqa: F401 (for the solvers)
from shaperules.forms import names as _names  # noqa: F401

from ._library import RULES

if TYPE_CHECKING:
    import shaperules as _sr
    from mypy.types import Type
else:
    # Each rule answers for the library of the hook being run (_library).
    _sr = RULES

_NO_FACTS = _shaperules.Facts()
_REDUCTIONS = frozenset(_shaperules.reduce_shape_names())


class _AxisSequence(list[int]):
    """An `axis` argument written as a tuple or a list, not as one integer.

    The entries are the same either way, and NumPy reads the two
    differently in one place: for an array with no axes `np.sum(a, axis=0)`
    is accepted and `np.sum(a, axis=(0,))` is an `AxisError`.
    """


def _axis_argument(axis: Sequence[int] | None) -> int | tuple[int, ...] | None:
    """An axis list of the plugin's as the argument the caller wrote."""
    if axis is None:
        return None
    if isinstance(axis, _AxisSequence) or len(axis) != 1:
        return tuple(axis)
    return axis[0]


def _run(unpack: UnpackType) -> Run:
    """The run of axes a `*Ts` stands for.

    One run per TypeVarTuple, named by its declaration, so two shapes
    over one `*Ts` share their leading axes. An unpacked `tuple[int,
    ...]` is `ANY_RUN`: nothing is known of it, not even that it equals
    itself.
    """
    inner = get_proper_type(unpack.type)
    if isinstance(inner, TypeVarTupleType):
        return Run(inner.fullname)
    return _sr.ANY_RUN


def _carry(dims: Sequence[int | Type]) -> tuple[Shape, dict[object, int | Type]]:
    """A shape of the plugin's for a rule that never compares two sizes.

    A literal size goes in as itself: a rule may read it (an axis of
    size 0 has no maximum, an axis squeezed must have size 1). Every
    other size goes in as a name of its own, whatever it is: a named
    size, a formula, an unknown, a plain `int`, `Any`. The rule moves it
    or drops it, and `_back` turns each name into the object it stands
    for. Nothing about the size is told to the rule, so the rule can
    prove nothing from it. A `*Ts` goes in as its run (`_run`).

    Returns:
        The shape for the rule, and the object behind each name.
    """
    shape: list[Dim | Run] = []
    held: dict[object, int | Type] = {}
    for position, size in enumerate(dims):
        if isinstance(size, int) and size >= 0:
            shape.append(size)
            continue
        if isinstance(size, UnpackType):
            run = _run(size)
            held[run] = size
            shape.append(run)
            continue
        # Also a negative literal: the stubs' type for a call the plugin
        # reported (`reshape(2, -1, n)` that cannot work) reads as a
        # shape with -1 in it. It is no size, so nothing is told of it.
        name = _sr.sym(f"axis{position}")
        held[name] = size
        shape.append(name)
    return tuple(shape), held


def _back(shape: Shape, held: dict[object, int | Type]) -> list[int | Type]:
    """A rule's shape as the plugin's sizes: see `_carry`."""
    return [size if isinstance(size, int) else held[size] for size in shape]


def _rule_dims(
    answer: Outcome[Shape], held: dict[object, int | Type], *, likely: bool = True
) -> list[int | Type] | Refusal | None:
    """What the plugin does with a rule's answer.

    Args:
        answer: The rule's answer.
        held: The object behind each name, from `_carry`.
        likely: Take the likely reading of an `Unknown`. A type checker
            does: the doubt is a size that may be 0 or an element type
            the shape does not show, and neither is an error to report.
            Off where the rank of the result is what is in doubt.

    Returns:
        The result's sizes for a `Known`; the refusal for a `Refused`;
        None when there is no answer to act on.
    """
    if isinstance(answer, Unknown):
        if not likely or not isinstance(answer.likely, Known):
            return None
        answer = answer.likely
    if isinstance(answer, Refused):
        return answer.refusal
    return _back(answer.value, held)


def _reduction_answer(op: str, shape: Shape, axis: int | tuple[int, ...] | None, keepdims: bool) -> Outcome[Shape]:
    """The shape a reduction leaves, by the reduction's numpy name.

    A name shaperules has no entry for (`reduce` of a ufunc) gets the
    rule of `np.sum`.
    """
    if op in _REDUCTIONS:
        return _sr.reduce_shape(op, shape, axis, keepdims)
    return _sr.reduce(shape, axis, keepdims)


def _normalized_axis(axis: int, rank: int) -> int | None:
    """One axis as a non-negative index, None when it is out of range."""
    fixed = _sr.normalize_axis(axis, rank)
    return None if isinstance(fixed, Refused) else fixed


def _asked(rule: Callable[..., Outcome[Any]], *args: object) -> Outcome[Any]:
    """What a rule that compares sizes answers, asked again with facts where it is in doubt (issue 595).

    Without `facts` a rule compares two formulas by their terms alone:
    `N*N` against `2*N+1` is in doubt. With `Facts()`, which says nothing
    of the names, it asks whether any whole `N` makes them equal, and
    refuses. The first answer settles nearly every call, so the second
    question is put only where the first is `Unknown`.
    """
    answer = rule(*args)
    if not isinstance(answer, Unknown):
        return answer
    proven = rule(*args, facts=_NO_FACTS)
    return answer if isinstance(proven, Unknown) else proven


def _compared(form: Form | None) -> Dim:
    """A size for a rule that compares sizes: broadcasting, the matrix product.

    Args:
        form: The size's canonical form when it is one the plugin may
            draw proofs from (a literal, a named size, a formula over
            names), else None: an unknown minted at a call site, a plain
            `int`, `Any`.

    Returns:
        The form as shaperules reads it, or a name no other size has.
        The rule proves nothing from such a name, not even that it
        equals itself on the other side, which is how the plugin treats
        an unknown (issue #63).
    """
    if form is None:
        return _sr.fresh("u")
    return _normalize(form)

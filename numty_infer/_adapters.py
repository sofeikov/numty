"""The view pipeline between two shapes, chosen and written as code (issue #597).

``shaperules.synthesize_adapter`` lists the proven ways from one shape to
another: ``(B, T, H*D)`` to ``(B, H, T, D)`` is ``reshape((B, T, H, D));
swapaxes(1, 2)``, and also ``reshape((B, T, D, H)); moveaxis(3, 1)``.
Every pipeline it lists has the right shape. They do not all put the same
value at the same place, and the shape alone cannot say which is meant.
This module keeps the one that is not a guess, or none.

- A ``reshape`` counts only when it splits axes into factors or merges
  neighbours, read in row-major order (`_reshaped`). ``(N, M)`` to ``(M, N)``
  by ``reshape`` has the right count and mixes rows with columns, so it is
  never taken, and neither is ``(2, 6)`` to ``(3, 4)``.
- Where nothing else is known, a split writes the factors in the order in
  which the target lists them: ``768`` for ``(B, 12, T, 64)`` is 12 rows
  of 64. That is how such an axis is laid out in row-major code.
- What is left must agree on where every axis of the source goes. The two
  ``N`` axes of ``(N, N, M)`` give two answers for ``(N, M, N)``: none.
- An axis can hold several `Part`s: after ``x.reshape(b, h * t, d)`` the
  middle one is ``H`` rows of ``T``, and so is an axis annotated ``H*T``
  (`written_axes`). A later ``reshape`` may cut it there, into ``(H, T)``,
  and not into ``(T, H)``: the shape is right and the values are mixed.
  Where the order of the factors is not known, the axis is moved whole or
  there is no answer.

`render` writes a pipeline in the words of one library.

Pure ``shaperules``, with no mypy import: `numty_plugin` uses it for its
notes and `_repair` for the source it writes.
"""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import shaperules as sr
from shaperules import forms
from shaperules.adapters import AdapterOp, AdapterStep
from shaperules.dims import AnyDim, Dim, Run, equal, normalize, prod
from shaperules.forms import PolyForm

_MAX_FACTORS = 8
_MAX_PRIMES = 14
_MAX_LITERAL = 2**32


@dataclass(frozen=True, slots=True)
class Part:
    """A stretch of an axis, in the order in which the values lie.

    Attributes:
        size: How many values it has.
        closed: The order of its factors is not known, so it may be
            moved and not be cut.
        root: Its number among the parts of the source.
        path: Which factor of it each cut took, empty for a whole one.
    """

    size: Dim
    closed: bool = False
    root: int = 0
    path: tuple[int, ...] = ()


Axes = tuple[tuple[Part, ...], ...]
"""The parts of each axis, outermost first. An axis of size 1 has none."""

Sizes = tuple[Dim, ...]


@dataclass(frozen=True, slots=True)
class Rendered:
    """A pipeline as code.

    Attributes:
        code: The expression after the pipeline.
        runs: Every size in it is a literal, an expression or -1. False
            when a size could only be written by its name.
    """

    code: str
    runs: bool


def whole_axes(shape: Sequence[Dim], *, closed: bool = False) -> Axes:
    """Each axis as one part."""
    return tuple(() if _is_one(size) else (Part(size, closed),) for size in shape)


def written_axes(annotation: str, shape: Sequence[Dim], name_text: Callable[[Dim], str]) -> Axes:
    """The axes of an annotated array: ``H*D`` is ``H`` rows of ``D``, in the order written.

    A size over names has no order of its own (``H*D`` equals ``D*H``), so
    a product not found in the text, or found in two orders, is closed.

    Args:
        annotation: The text of the annotation, or of several.
        shape: The sizes.
        name_text: A name of a size as the text has it.
    """
    orders: dict[tuple[str, ...], set[tuple[str, ...]]] = {}
    for word in re.findall(r"\w+(?:\*\w+)+", annotation):
        written = tuple(word.split("*"))
        orders.setdefault(tuple(sorted(written)), set()).add(written)
    out: list[tuple[Part, ...]] = []
    for size in shape:
        factors = {name_text(factor): factor for factor in _factors(size)}
        names = sorted(name_text(factor) for factor in _factors(size))
        found = orders.get(tuple(names), set())
        if isinstance(size, int) or len(names) == 1:
            out.extend(whole_axes((size,)))
        elif len(found) == 1:
            out.append(tuple(Part(factors[name]) for name in next(iter(found))))
        else:
            out.append((Part(size, closed=True),))
    return tuple(out)


def _factors(size: Dim) -> list[Dim]:
    """The factors of a product of names, ``2*N*M`` as 2, N and M. An empty list for any other size."""
    if not isinstance(size, PolyForm) or len(size.terms) != 1:
        return []
    ((factors, coefficient),) = size.terms
    if any(not isinstance(factor, str) for factor in factors):
        return []
    named = [normalize(forms.atom(factor)) for factor in factors if isinstance(factor, str)]
    return [*([coefficient] if coefficient != 1 else []), *named]


def contradicts(axes: Axes, written: Axes) -> bool:
    """Whether an axis holds the factors of a product in another order than the one written."""
    return any(
        len(own) == len(other) > 1 and any(not equal(a.size, b.size) for a, b in zip(own, other))
        for own, other in zip(axes, written)
    )


def search_rules(library: str) -> Any:
    """The rules to search a library's pipelines and repairs with.

    For NumPy shaperules also proves whether each pipeline copies. With
    products of three names that takes tens of seconds, and nothing here
    reads the answer. JAX has the same shape rules for the view calls.
    """
    return sr.library("jax" if library == "numpy" else library)


def choose_adapter(
    library: str, source: Sequence[Any], target: Sequence[Any], axes: Axes | None = None
) -> tuple[AdapterStep, ...] | None:
    """The one shortest pipeline from `source` to `target`, None when there is none or more than one.

    Args:
        library: ``numpy``, ``jax``, ``torch``, ``mlx`` or ``array-api-strict``.
        source: The sizes there are. A run of axes or a size nothing is
            known of (``ANY``) gives None.
        target: The sizes asked for.
        axes: What the axes of the source are made of. By default each is
            one part, which may be cut in the order the target lists.
    """
    if any(isinstance(size, (Run, AnyDim)) or size == 0 for size in (*source, *target)):
        return None
    return _choose(library, tuple(source), tuple(target), whole_axes(source) if axes is None else axes)


@lru_cache(maxsize=1024)
def _choose(library: str, source: Sizes, target: Sizes, axes: Axes) -> tuple[AdapterStep, ...] | None:
    found = _pipelines(library, source, target)
    if () in found:
        return None  # the shapes are equal: nothing to adapt
    # A longer pipeline is not taken where the shortest is refused: it only
    # goes round the coincidence that made the shortest one fit.
    shortest = min(map(len, found), default=0)
    kept = [
        (steps, moved)
        for steps in found
        if len(steps) == shortest and (moved := axes_after(axes, steps)) is not None
    ]
    if len({moved for _, moved in kept}) > 1:
        kept = [(steps, moved) for steps, moved in kept if _splits_in_order(moved)]
    if len({moved for _, moved in kept}) != 1 or cuts_closed(kept[0][1]):
        return None
    return min((steps for steps, _ in kept), key=lambda steps: sum(step.op is AdapterOp.RESHAPE for step in steps))


def _pipelines(library: str, source: Sizes, target: Sizes) -> list[tuple[AdapterStep, ...]]:
    """Every pipeline shaperules finds, none when the search would take too long.

    When both shapes have the same products, ``(C*H*W, N)`` and
    ``(N, C*H*W)``, each goes into the search as one name, and so do
    literals. The only other answer as short is one ``reshape``, as from
    ``(N, N*M)`` to ``(N*M, N)``.
    """
    names: dict[Dim, Dim] = {}
    for kind in (PolyForm, int):
        own, asked_for = (
            Counter(size for size in shape if isinstance(size, kind) and not _is_one(size) and not _is_name(size))
            for shape in (source, target)
        )
        if own == asked_for:
            names |= {size: sr.fresh("whole") for size in own}
    whole = {name: size for size, name in names.items()}
    start, end = (tuple(names.get(size, size) for size in shape) for shape in (source, target))
    if not _in_reach(start, end) or not equal(prod(start), prod(end)):
        return []
    try:
        # The standard has the view calls as functions, with the shapes they have as methods elsewhere.
        found = search_rules("jax" if library == "array-api-strict" else library).synthesize_adapter(start, expect=end)
    except ValueError:
        return []
    pipelines = [
        tuple(
            AdapterStep(step.op, (tuple(whole.get(size, size) for size in step.args[0]),))
            if step.op is AdapterOp.RESHAPE else step
            for step in adapter.steps
        )
        for adapter in found
    ]
    return [*pipelines, (AdapterStep(AdapterOp.RESHAPE, (target,)),)] if names and pipelines else pipelines


def _in_reach(source: Sizes, target: Sizes) -> bool:
    """Whether there are few enough factors to try them all.

    A number is cut into primes, and the ways to share those out grow
    fast. Several numbers made into several others, with names around
    them, are not searched.
    """
    if not (has_few_factors(source) and has_few_factors(target)):
        return False
    before, after = (Counter(_numbers_in(shape)) for shape in (source, target))
    if any(sum(map(_prime_count, own.elements())) > _MAX_PRIMES for own in (before, after)):
        return False
    recut = min((before - after).total(), (after - before).total()) > 1
    return not (recut and any(isinstance(size, PolyForm) for size in source))


def has_few_factors(shape: Sizes) -> bool:
    """Whether a shape has at most 8 axes, and its sizes at most 8 names and numbers together."""
    numbers = _numbers_in(shape)
    factors = sum(len(_names_in(size)) for size in shape) + len(numbers)
    return max(len(shape), factors) <= _MAX_FACTORS and max(numbers, default=1) <= _MAX_LITERAL


def _numbers_in(shape: Sizes) -> list[int]:
    """The numbers above 1 in the sizes: a literal, and the 2 of ``2*N``."""
    return [number for size in shape if (number := _number_in(size)) > 1]


def _is_name(size: Dim) -> bool:
    return isinstance(size, PolyForm) and forms.as_name(size) is not None


def _names_in(size: Dim) -> tuple[Any, ...]:
    """The factors of a size that are not a number, those of its longest term."""
    return max((factors for factors, _ in size.terms), key=len, default=()) if isinstance(size, PolyForm) else ()


def _number_in(size: Dim) -> int:
    """A literal size, or the largest number in a size over names."""
    if isinstance(size, PolyForm):
        return max((abs(number) for _, number in size.terms), default=1)
    return size if isinstance(size, int) else 1


def _prime_count(value: int) -> int:
    """How many primes a literal size is the product of."""
    count, prime = 0, 2
    while prime * prime <= value:
        while value % prime == 0:
            value //= prime
            count += 1
        prime += 1
    return count + (value > 1)


def axes_after(axes: Axes, steps: Sequence[AdapterStep]) -> Axes | None:
    """Where each part of an array ends up after a pipeline. Axes of size 1 are left out.

    None when a ``reshape`` mixes axes instead of cutting and merging
    them. A literal is cut only into whole axes, ``12`` to ``(3, 4)``: a 2
    out of a 6 that joins another axis is a coincidence of numbers.
    """
    moved: Axes | None = _numbered(axes)
    for step in steps:
        moved = None if moved is None else axes_after_step(moved, step)
    if moved is None or any(
        len(parts) > 1 and any(part.path and isinstance(part.size, int) for part in parts) for parts in moved
    ):
        return None
    return tuple(parts for parts in moved if parts)


def _numbered(axes: Axes) -> Axes:
    """The parts, each a whole one with a number of its own."""
    numbers = iter(range(sum(map(len, axes))))
    return tuple(tuple(Part(part.size, part.closed, next(numbers)) for part in parts) for parts in axes)


def cuts_closed(axes: Axes) -> bool:
    """Whether a pipeline cut a part whose factors have no known order."""
    return any(part.closed and part.path for parts in axes for part in parts)


def axes_after_step(axes: Axes, step: AdapterStep) -> Axes | None:
    """The parts of each axis after one step, None when a ``reshape`` mixes axes."""
    if step.op is AdapterOp.RESHAPE:
        return _reshaped(axes, step.args[0])
    if step.op is AdapterOp.SQUEEZE:
        gone = _axes(step.args[0], len(axes))
        return tuple(parts for i, parts in enumerate(axes) if i not in gone)
    if step.op is AdapterOp.EXPAND_DIMS:
        held = list(axes)
        for axis in sorted(_axes(step.args[0], len(axes) + _count(step.args[0]))):
            held.insert(axis, ())
        return tuple(held)
    return tuple(axes[i] for i in permutation(step.op, step.args, len(axes)))


def _is_one(size: Dim) -> bool:
    return isinstance(size, int) and size == 1


def _count(axis: int | tuple[int, ...]) -> int:
    return len(axis) if isinstance(axis, tuple) else 1


def _axes(axis: int | tuple[int, ...], rank: int) -> set[int]:
    return {a % rank for a in (axis if isinstance(axis, tuple) else (axis,))}


def permutation(op: AdapterOp, args: tuple[Any, ...], rank: int) -> tuple[int, ...]:
    """The axes order of a ``transpose``, ``swapaxes`` or ``moveaxis`` step."""
    if op is AdapterOp.TRANSPOSE:
        return tuple(a % rank for a in args[0]) if args else tuple(reversed(range(rank)))
    order = list(range(rank))
    first, second = args[0] % rank, args[1] % rank
    if op is AdapterOp.SWAPAXES:
        order[first], order[second] = order[second], order[first]
    else:
        order.insert(second, order.pop(first))
    return tuple(order)


def _divide(whole: Dim, part: Dim) -> Dim | None:
    """``whole / part`` when it is a size for every value of the names, else None."""
    if isinstance(whole, AnyDim) or isinstance(part, AnyDim):
        return None
    if isinstance(whole, int) and isinstance(part, int):
        return whole // part if part and whole % part == 0 else None
    quotient = forms.exact_div(_form(whole), _form(part))
    return None if quotient is None else normalize(quotient)


def _form(size: int | PolyForm) -> PolyForm:
    return forms.const(size) if isinstance(size, int) else size


def _reshaped(axes: Axes, target: Sequence[Dim]) -> Axes | None:
    """The parts each axis of a reshape's target holds, None when the reshape mixes axes.

    The parts and the target are read outermost first and cut where either
    one ends: ``(B, H*W)`` to ``(B*H, W)`` is the cuts ``B``, ``H``, ``W``.
    Two that share no such cut (``N`` against ``M``) are mixed.
    """
    parts = [part for own in axes for part in own]
    wanted = [j for j, size in enumerate(target) if not _is_one(size)]
    cuts: list[list[tuple[int, Dim]]] = [[] for _ in parts]  # of each part: target axis, size
    s = t = 0
    left: Dim = parts[0].size if parts else 1
    want: Dim = target[wanted[0]] if wanted else 1
    while s < len(parts) and t < len(wanted):
        if equal(left, want):
            cut, rest_left, rest_want = left, None, None
        elif (rest := _divide(want, left)) is not None:
            cut, rest_left, rest_want = left, None, rest
        elif (rest := _divide(left, want)) is not None:
            cut, rest_left, rest_want = want, rest, None
        else:
            return None
        cuts[s].append((wanted[t], cut))
        if rest_left is None:
            s += 1
        if rest_want is None:
            t += 1
        left = rest_left if rest_left is not None else (parts[s].size if s < len(parts) else 1)
        want = rest_want if rest_want is not None else (target[wanted[t]] if t < len(wanted) else 1)
    if s < len(parts) or t < len(wanted):
        return None
    out: list[tuple[Part, ...]] = [() for _ in target]
    for part, own in zip(parts, cuts):
        for k, (j, size) in enumerate(own):
            out[j] += (part if len(own) == 1 else Part(size, part.closed, part.root, (*part.path, k)),)
    return tuple(out)


def _splits_in_order(axes: Axes) -> bool:
    """Whether the factors of every part that was cut stand in the order the target lists them."""
    last: dict[int, tuple[int, ...]] = {}
    for part in (part for parts in axes for part in parts):
        if part.root in last and part.path <= last[part.root]:
            return False
        last[part.root] = part.path
    return True


def copies(source: Sequence[Any], steps: Sequence[AdapterStep]) -> bool:
    """Whether the pipeline copies the data of an array in row-major order whose axes are all longer than 1.

    A ``reshape`` is a view of such an array until it merges two parts
    that are not next to each other in the source.
    """
    moved = axes_after(whole_axes(source), steps) or ()
    order = sorted((part.root, part.path) for parts in moved for part in parts)
    return any(
        order.index((after.root, after.path)) != order.index((before.root, before.path)) + 1
        for parts in moved
        for before, after in zip(parts, parts[1:])
    )


def render(
    text: str,
    source: Sequence[Dim],
    steps: Sequence[AdapterStep],
    library: str,
    size_text: Callable[[Dim], str | None],
    name_text: Callable[[Dim], str],
    namespace: str = "xp",
) -> Rendered:
    """`text` after `steps`, in the words of `library`.

    ``swapaxes`` and ``squeeze`` are methods of every array type but
    torch's, which has ``transpose`` and ``permute``; a longer
    permutation is ``transpose(...)`` or ``permute(...)``, so no module
    alias is needed. An axis of size 1 is added by ``[:, None]``, or by
    torch's ``unsqueeze``. An array of the Array API standard has none of
    these methods: there they are functions of `namespace`.

    A size in a ``reshape`` is a literal, or `size_text`'s expression for
    it (``x.shape[0]``). One size with no expression is -1. When two or
    more have none, a product is written out (``x.shape[1] * x.shape[2]``)
    until one is left. When that is not enough, one -1 cannot stand for
    them all, and the call has `name_text`'s names in every place: read
    them as those sizes.

    Args:
        text: The operand, already in parentheses if it needs them.
        source: The operand's sizes.
        steps: `Adapter.steps`.
        library: ``numpy``, ``jax``, ``torch``, ``mlx`` or ``array-api-strict``.
        size_text: An expression that is the size at run time, or None.
        name_text: The size by name.
        namespace: The function's name for its Array API namespace.
    """
    portable = library == "array-api-strict"
    torch = library == "torch"
    rank = len(source)
    runs = True
    for step in steps:
        if step.op is AdapterOp.RESHAPE:
            sizes, exact = _reshape_sizes(step.args[0], size_text, name_text)
            runs = runs and exact
            text = f"{namespace}.reshape({text}, {sizes})" if portable else f"{text}.reshape({sizes})"
            rank = len(step.args[0])
        elif step.op is AdapterOp.SQUEEZE:
            axes = sorted(_axes(step.args[0], rank))
            which = axes[0] if len(axes) == 1 else tuple(axes)
            text = f"{namespace}.squeeze({text}, axis={which})" if portable else f"{text}.squeeze({which})"
            rank -= len(axes)
        elif step.op is AdapterOp.EXPAND_DIMS:
            rank += _count(step.args[0])
            axes = sorted(_axes(step.args[0], rank))
            if portable and axes != [rank - 1]:
                for axis in axes:
                    text = f"{namespace}.expand_dims({text}, axis={axis})"
            elif torch:
                text += "".join(f".unsqueeze({axis})" for axis in axes)
            else:
                text += f"[{_new_axes(axes, rank)}]"
        elif portable:
            text = f"{namespace}.permute_dims({text}, {permutation(step.op, step.args, rank)})"
        elif step.op is AdapterOp.SWAPAXES:
            text += f".{'transpose' if torch else 'swapaxes'}({step.args[0]}, {step.args[1]})"
        else:
            order = ", ".join(str(a) for a in permutation(step.op, step.args, rank))
            text += f".{'permute' if torch else 'transpose'}({order})"
    return Rendered(text, runs)


def _new_axes(axes: Sequence[int], rank: int) -> str:
    """The index that adds axes of size 1 at `axes` of the result: ``None``, ``..., None``, ``:, None``."""
    if rank > 1 and list(axes) == [rank - 1]:
        return "..., None"
    return ", ".join("None" if i in axes else ":" for i in range(axes[-1] + 1))


def _product_text(size: Dim, size_text: Callable[[Dim], str | None]) -> str | None:
    """A product of names with an expression each, ``x.shape[1] * x.shape[2]``, else None."""
    factors = _factors(size)
    texts = [str(factor) if isinstance(factor, int) else size_text(factor) for factor in factors]
    if not texts or any(text is None for text in texts):
        return None
    return " * ".join(text for text in texts if text is not None)


def _reshape_sizes(
    target: Sequence[Dim], size_text: Callable[[Dim], str | None], name_text: Callable[[Dim], str]
) -> tuple[str, bool]:
    """A reshape's target as a tuple in code, and whether it runs as written."""
    written = [str(size) if isinstance(size, int) else size_text(size) for size in target]
    for i, size in enumerate(target):
        if written.count(None) > 1 and written[i] is None:
            written[i] = _product_text(size, size_text)
    exact = written.count(None) <= 1
    parts = [("-1" if part is None else part) for part in written] if exact else [name_text(size) for size in target]
    return f"({', '.join(parts)}{',' if len(parts) == 1 else ''})", exact

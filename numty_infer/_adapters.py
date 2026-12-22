"""The view pipeline between two shapes, chosen and written as code (issue #597).

``shaperules.synthesize_adapter`` lists the proven ways from one shape to
another: ``(B, T, H*D)`` to ``(B, H, T, D)`` is ``reshape((B, T, H, D));
swapaxes(1, 2)``, and also ``reshape((B, T, D, H)); moveaxis(3, 1)``.
Every pipeline it lists has the right shape. They do not all put the same
value at the same place, and the shape alone cannot say which is meant.
This module keeps the one that is not a guess, or none.

- A ``reshape`` counts only when it splits axes into factors or merges
  neighbours, read in row-major order (`_split`). ``(N, M)`` to ``(M, N)``
  by ``reshape`` has the right count and mixes rows with columns, so it is
  never taken, and neither is ``(2, 6)`` to ``(3, 4)``.
- A split writes the factors in the order in which the target lists them:
  ``H`` before ``D`` above. That is how such an axis is laid out in
  row-major code, and it settles which half of a split goes where.
- What is left must agree on where every axis of the source goes. The two
  ``N`` axes of ``(N, N, M)`` give two answers for ``(N, M, N)``: none.

`render` writes a pipeline in the words of one library.

Pure ``shaperules``, with no mypy import: `numty_plugin` uses it for its
notes and `_repair` for the source it writes.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import shaperules as sr
from shaperules import forms
from shaperules.adapters import Adapter, AdapterOp, AdapterStep
from shaperules.dims import AnyDim, Dim, Run, equal, names, normalize, prod
from shaperules.forms import PolyForm

Piece = tuple[int, tuple[int, ...]]
"""A part of a source axis: the axis, and which factor of it each split took."""

Origins = tuple[tuple[Piece, ...], ...]
"""For each axis that is not of size 1, the source pieces it holds, outermost first."""

_MAX_RANK = 8
_MAX_PRIMES = 14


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


def choose_adapter(rules: Any, source: Sequence[Any], target: Sequence[Any]) -> Adapter | None:
    """The one shortest pipeline from `source` to `target`, None when there is none or more than one.

    Args:
        rules: ``shaperules`` or one library's rules, whose
            ``synthesize_adapter`` proves the pipelines.
        source: The sizes there are. A run of axes or a size nothing is
            known of (``ANY``) gives None.
        target: The sizes asked for.
    """
    if not _in_reach(source, target) or not equal(prod(source), prod(target)):
        return None
    try:
        found = rules.synthesize_adapter(tuple(source), expect=tuple(target))
    except ValueError:
        return None
    if any(not adapter.steps for adapter in found):
        return None  # the shapes are equal: nothing to adapt
    # A longer pipeline is not taken where the shortest is refused: it only
    # goes round the coincidence that made the shortest one fit.
    shortest = min((len(adapter.steps) for adapter in found), default=0)
    short = [adapter for adapter in found if len(adapter.steps) == shortest]
    kept = [(adapter, origins) for adapter in short if (origins := axes_after(source, adapter.steps)) is not None]
    if len({origins for _, origins in kept}) > 1:
        kept = [(adapter, origins) for adapter, origins in kept if _splits_in_order(origins)]
    if len({origins for _, origins in kept}) != 1:
        return None
    return min((adapter for adapter, _ in kept), key=_reshapes)


def _reshapes(adapter: Adapter) -> int:
    return sum(step.op is AdapterOp.RESHAPE for step in adapter.steps)


def _in_reach(source: Sequence[Any], target: Sequence[Any]) -> bool:
    """Whether the search may run: sizes only, none 0, and few enough factors to try them all.

    Literals that are the same ones on both sides are moved whole.
    Others are cut into primes, and the ways to share those out grow fast.
    """
    if any(len(shape) > _MAX_RANK for shape in (source, target)):
        return False
    if any(isinstance(size, (Run, AnyDim)) or size == 0 for size in (*source, *target)):
        return False
    literals = [sorted(size for size in shape if isinstance(size, int)) for shape in (source, target)]
    if literals[0] == literals[1]:
        return True
    return all(sum(_prime_count(size) for size in own) <= _MAX_PRIMES for own in literals)


def _prime_count(value: int) -> int:
    """How many primes a literal size is the product of."""
    count, prime = 0, 2
    while prime * prime <= value:
        while value % prime == 0:
            value //= prime
            count += 1
        prime += 1
    return count + (value > 1)


def axes_after(source: Sequence[Dim], steps: Sequence[AdapterStep]) -> Origins | None:
    """Where each axis of `source` ends up, None when a ``reshape`` mixes axes instead of splitting them."""
    sizes: list[Dim] = list(source)
    held: list[tuple[Piece, ...]] = [() if _is_one(size) else ((i, ()),) for i, size in enumerate(sizes)]
    literal: set[Piece] = set()  # the pieces cut out of an axis as a number
    for step in steps:
        if step.op is AdapterOp.RESHAPE:
            target = list(step.args[0])
            moved = _split(sizes, target, held, literal)
            if moved is None:
                return None
            sizes, held = target, moved
        elif step.op is AdapterOp.SQUEEZE:
            gone = _axes(step.args[0], len(sizes))
            sizes = [size for i, size in enumerate(sizes) if i not in gone]
            held = [pieces for i, pieces in enumerate(held) if i not in gone]
        elif step.op is AdapterOp.EXPAND_DIMS:
            for axis in sorted(_axes(step.args[0], len(sizes) + _count(step.args[0]))):
                sizes.insert(axis, 1)
                held.insert(axis, ())
        else:
            order = permutation(step.op, step.args, len(sizes))
            sizes, held = [sizes[i] for i in order], [held[i] for i in order]
    return tuple(pieces for size, pieces in zip(sizes, held) if not _is_one(size))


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


def _split(
    source: Sequence[Dim], target: Sequence[Dim], held: Sequence[tuple[Piece, ...]], literal: set[Piece]
) -> list[tuple[Piece, ...]] | None:
    """The pieces each axis of a reshape's target holds, None when the reshape mixes axes.

    Both shapes are read outermost axis first and cut where either one
    ends: ``(B, H*W)`` to ``(B*H, W)`` is the cuts ``B``, ``H``, ``W``.
    Two axes that share no such cut (``N`` against ``M``) are mixed. A
    literal is cut only into whole axes, ``12`` to ``(3, 4)``: a 2 out
    of a 6 that joins another axis is a coincidence of numbers.
    """
    cuts: list[tuple[int, int, Dim]] = []  # source axis, target axis, size
    sources = [i for i, size in enumerate(source) if not _is_one(size)]
    targets = [j for j, size in enumerate(target) if not _is_one(size)]
    s = t = 0
    left: Dim = source[sources[0]] if sources else 1
    want: Dim = target[targets[0]] if targets else 1
    while s < len(sources) and t < len(targets):
        if equal(left, want):
            cut, rest_left, rest_want = left, None, None
        elif (rest := _divide(want, left)) is not None:
            cut, rest_left, rest_want = left, None, rest
        elif (rest := _divide(left, want)) is not None:
            cut, rest_left, rest_want = want, rest, None
        else:
            return None
        cuts.append((sources[s], targets[t], cut))
        if rest_left is None:
            s += 1
        if rest_want is None:
            t += 1
        left = rest_left if rest_left is not None else (source[sources[s]] if s < len(sources) else 1)
        want = rest_want if rest_want is not None else (target[targets[t]] if t < len(targets) else 1)
    if s < len(sources) or t < len(targets):
        return None
    parts = {i: [cut for cut in cuts if cut[0] == i] for i in sources}
    out: list[tuple[Piece, ...]] = [() for _ in target]
    for i, own in parts.items():
        if len(own) == 1:
            out[own[0][1]] += held[i]
            continue
        if len(held[i]) != 1:
            return None
        ((axis, path),) = held[i]
        for k, (_, j, size) in enumerate(own):
            out[j] += ((axis, (*path, k)),)
            if isinstance(size, int):
                literal.add((axis, (*path, k)))
    if any(len(pieces) > 1 and any(piece in literal for piece in pieces) for pieces in out):
        return None
    return out


def _splits_in_order(origins: Origins) -> bool:
    """Whether the factors of every split axis stand in the order the target lists them."""
    last: dict[int, tuple[int, ...]] = {}
    for axis, path in (piece for pieces in origins for piece in pieces):
        if axis in last and path <= last[axis]:
            return False
        last[axis] = path
    return True


def copies(rules: Any, source: Sequence[Any], adapter: Adapter) -> bool:
    """Whether the pipeline copies the data whenever every axis is longer than 1.

    A size of 1 can turn a copy into a view, so the plain answer for a
    ``reshape`` after a ``swapaxes`` over names is only "it depends".
    NumPy's rules say this; the other libraries leave it to the compiler.
    """
    facts = sr.Facts()
    for name in names(tuple(source)):
        facts = facts.at_least(name, 2)
    again = rules.synthesize_adapter(tuple(source), expect=adapter.result, facts=facts)
    return any(found.steps == adapter.steps and found.zero_copy is False for found in again)


def render(
    text: str,
    source: Sequence[Dim],
    steps: Sequence[AdapterStep],
    library: str,
    size_text: Callable[[Dim], str | None],
    name_text: Callable[[Dim], str],
) -> Rendered:
    """`text` after `steps`, in the words of `library`.

    ``swapaxes`` and ``squeeze`` are methods of every array type but
    torch's, which has ``transpose`` and ``permute``; a longer
    permutation is ``transpose(...)`` or ``permute(...)``, so no module
    alias is needed. An axis of size 1 is added by ``[:, None]``, or by
    torch's ``unsqueeze``.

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
        library: ``numpy``, ``jax``, ``torch`` or ``mlx``.
        size_text: An expression that is the size at run time, or None.
        name_text: The size by name.
    """
    torch = library == "torch"
    rank = len(source)
    runs = True
    for step in steps:
        if step.op is AdapterOp.RESHAPE:
            sizes, exact = _reshape_sizes(step.args[0], size_text, name_text)
            runs = runs and exact
            text += f".reshape({sizes})"
            rank = len(step.args[0])
        elif step.op is AdapterOp.SQUEEZE:
            axes = sorted(_axes(step.args[0], rank))
            text += f".squeeze({axes[0] if len(axes) == 1 else tuple(axes)})"
            rank -= len(axes)
        elif step.op is AdapterOp.EXPAND_DIMS:
            rank += _count(step.args[0])
            axes = sorted(_axes(step.args[0], rank))
            if torch:
                text += "".join(f".unsqueeze({axis})" for axis in axes)
            else:
                text += f"[{_new_axes(axes, rank)}]"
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
    if not isinstance(size, PolyForm) or len(size.terms) != 1:
        return None
    ((factors, coefficient),) = size.terms
    if any(not isinstance(factor, str) for factor in factors):
        return None
    texts = [size_text(normalize(forms.atom(factor))) for factor in factors if isinstance(factor, str)]
    if any(text is None for text in texts):
        return None
    return " * ".join([str(coefficient)] * (coefficient != 1) + [text for text in texts if text is not None])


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

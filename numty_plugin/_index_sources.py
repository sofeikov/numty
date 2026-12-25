"""_index_sources.py — sizes and records an index reads from its source code
(issue 333): the size of a slice whose bounds or step are sizes, and the
value a name was given by a tuple target (`r, c = a, b`). Kept out of
_indexing.py, which is near the 2000-line limit. Top-level imports go to
earlier layers only (tests/test_layout.py, _LAYERS); a function-local
facade import is used only for a monkeypatch seam (_LAZY_SEAMS).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from mypy.nodes import (
    AssignmentStmt, Block, Expression, ListExpr, NameExpr, OperatorAssignmentStmt, OpExpr, SliceExpr, StarExpr,
    TupleExpr, UnaryExpr,
)
from mypy.types import Type, TypeVarType

from ._bindings import _single_rvalue_of
from shaperules import forms as _sf
from ._forms import _names as _size_names
from shaperules.forms import PolyForm

from ._forms import _form_has_unknown, _is_unknown_fullname, _linear_coeffs
from ._rules import AnyDim, Known, Run, Unknown, _names, _sr
from ._types import _int_expr_dim, _rule_size

if TYPE_CHECKING:
    from mypy.plugin import FunctionContext, MethodContext


def _never_negative(form: PolyForm) -> bool:
    """At least 0 for all sizes: no negative coefficient or constant."""
    low = _sf.lower_bound(form)
    return low is not None and low >= 0


def _never_positive(form: PolyForm) -> bool:
    """At most 0 for all sizes: no positive coefficient or constant."""
    high = _sf.upper_bound(form)
    return high is not None and high <= 0


def _counts_from_end(form: PolyForm) -> bool:
    """At most 0 with every size at least 1, and below it once they are larger: `-K`, `1-K`, `-2`.

    `2-K` is not: it is a place from the front for `K` of 1, and one from
    the end for `K` of 3.
    """
    below = [coeff for mono, coeff in form.terms if mono]
    return all(coeff < 0 for coeff in below) and _sf.constant(form) + sum(below) <= 0 and form != _sf.ZERO


def _fits_long_axis(form: PolyForm) -> bool:
    """At least 0 once the sizes are large enough, with no name subtracted.

    `M-1` qualifies (the "axis long enough" assumption `x[1:]` makes too);
    `M-N` does not (N may be the larger), nor does `-1`.
    """
    if _sf.lower_bound(form) is None:
        return False
    return _sf.constant(form) >= 0 or any(mono for mono, _ in form.terms)


def _placed(whole: PolyForm, bound: PolyForm, negated: bool) -> tuple[PolyForm, bool] | None:
    """Where a slice bound stands on the axis, and whether it counts from the front; None when that is not known.

    `x[:b]` takes the elements before `b`, so its length is the place of
    `b`: shaperules' `slice_length` gives it where one form holds for
    every size, as it does for a bound past an end (`N+1` on `N` stands
    at `N`). Any other bound is assumed inside the axis, and one that is
    0 or less, or is written with a minus (`-k`, `-(n - m)`), counts from
    the end: `1-K` stands at `N-K+1`. An `int` variable may be negative,
    so a bound with one proves no clip.
    """
    if not _form_has_unknown(bound):
        answer = _sr.slice_length(whole, slice(None, bound))
        if isinstance(answer, Known) and not isinstance(answer.value, AnyDim):
            return _sf.const(answer.value) if isinstance(answer.value, int) else answer.value, True
    if negated or _counts_from_end(bound):
        return _sf.add(whole, bound), False
    if _sf.lower_bound(bound) is None and _sf.upper_bound(bound) is not None:
        return None
    return bound, True


class _FromEnd:
    """A slice bound written `-k` with `k` an `int` variable (`x[:-k]`, issue 359).

    It counts from the end, as a negative literal does, when `k` is
    positive (`x[:-0]` is empty, which nothing about `?k` rules out: such
    a size is an unknown, compared only under the numty-names code).
    """

    __slots__ = ("dim",)

    def __init__(self, dim: Type) -> None:
        self.dim = dim


def _is_size_bound(bound: object) -> bool:
    """A slice bound that is a size, or one counted from the end."""
    return isinstance(bound, (Type, _FromEnd))


# (start, stop) of the unit-step slices that take one element of any
# non-empty axis: `[:1]`, `[0:1]`, `[-1:]`.
_ONE_ELEMENT = frozenset({(None, 1), (0, 1), (-1, None)})


def _sliced_size(
    ctx: FunctionContext | MethodContext, dim: int, size: int | Type, begin: object, end: object, stride: object
) -> int | Type | None:
    """The length of a slice with literal bounds over an axis that is not a literal.

    The rule is shaperules' `slice_length`. It proves a length where
    one holds for every size of the axis: a whole axis by a step (`N`
    by `::2` is `(N+1)//2`), or bounds the axis is known to reach
    (`N+2` by `1:-1` is `N`, `N+2` by `-2:` is 2). Where the length
    depends on how the axis compares with the bounds it gives a likely
    reading, for an axis longer than them. The plugin takes that one
    for a unit step from a start at or after 0 to an end counted from
    the back (`N` by `1:-1` is `N-2`, issue #62): the reading a person
    means there. For a positive end or a start from the back it does
    not (`N` by `:3` is 3 only when `N` is at least 3), and the caller
    mints an unknown, except for the one-element slices `:1`, `0:1` and
    `-1:` of a named axis, which are 1 on the same reading that makes
    `1:` `N-1` (issue 406).

    Returns:
        The length, or None when the plugin claims none.
    """
    from numty_plugin import _materialize_dim
    if "unknown" in (begin, end, stride) or stride == 0:
        return None
    bounds: list[int | None] = []
    for bound in (begin, end, stride):
        if bound != "missing" and not isinstance(bound, int):
            return None
        bounds.append(bound if isinstance(bound, int) else None)
    held: dict[object, int | Type] = {}
    axis = _rule_size(size, held)
    if isinstance(axis, Run):
        return None
    answer = _sr.slice_length(axis, slice(*bounds))
    if isinstance(answer, Unknown):
        start, stop, step = bounds
        unit = step in (None, 1)
        if unit and (start, stop) in _ONE_ELEMENT and not any("#" in name for name in _names(axis)):
            # `[:1]`, `[0:1]`, `[-1:]` of a named axis: 1, on the reading
            # that makes `[1:]` `N-1`, an axis of at least one (issue 406).
            return 1
        meant = unit and (start is None or start >= 0) and (stop is None or stop < 0)
        if not meant or not isinstance(answer.likely, Known):
            return None
        answer = answer.likely
    if not isinstance(answer, Known):
        return None
    length = answer.value
    if isinstance(length, int):
        return length
    if length == axis:
        return size
    if isinstance(length, AnyDim) or any("#" in name for name in _names(length)):
        # A length over a size nothing is known of.
        return None
    return _materialize_dim(ctx, "slice", dim, length, prefer=size if isinstance(size, TypeVarType) else None)


def _symbolic_slice(
    ctx: MethodContext | FunctionContext, dim: int, size: int | Type, begin: object, end: object, stride: object
) -> int | Type | None:
    """The size of `a[b:e]` with a bound that is a size, else None.

    `e - b`, with the axis size for a missing end. A bound past the end
    for every size stands at the end (`x[1:n+1]` on `N` is `N-1`), and a
    bound that is 0 or less counts from the end (`x[k-1:1-k]` is
    `N-2*K+2`), as a negative literal does: see `_placed`. This holds
    when the bounds are inside the axis; numpy clips them otherwise. So the answer is given when an
    `int` variable is left in it (such a size is an unknown, nothing is
    proved from it, and it is compared only under the numty-names code:
    `N-?k` against `N-?k+1` are 1 apart; `x[i:i + 1]` is 1, and `x[:-k]`
    is `N-?k`), or when the bounds are over
    names alone (issue 333): `s[:n]` with `n = X.shape[1]` on an `M+1`
    axis is `(M,)`. A bound over names is assumed inside the axis, as
    one with an `int` variable is (issue 407): `x[:n]` with `n: N` on an
    `M` axis is `(N,)`, and `B[m:, n:]` of `(N+S, M+P)` is
    `(N+S-M, M+P-N)`, so a block placed with swapped offsets is
    reported under the numty-names code. A start that may be negative
    (`x[n - m:]`) or a width that is never positive gives no answer.
    """
    from numty_plugin import _materialize_dim, _resolve_dim

    if not _is_size_bound(begin) and not _is_size_bound(end):
        return None
    if stride not in ("missing", 1):
        return None
    whole = _resolve_dim(size)
    if whole is None:
        return None

    def position(bound: object, missing: PolyForm) -> tuple[PolyForm, bool] | None:
        if bound == "missing":
            return missing, True
        if isinstance(bound, bool):
            return None
        if isinstance(bound, int):
            form = _sf.const(bound)
        elif isinstance(bound, Type):
            form = _resolve_dim(bound)
        elif isinstance(bound, _FromEnd):
            form = _resolve_dim(bound.dim)
            form = None if form is None else _sf.neg(form)
        else:
            return None
        return None if form is None else _placed(whole, form, isinstance(bound, _FromEnd))

    first, last = position(begin, _sf.ZERO), position(end, whole)
    if first is None or last is None:
        return None
    (lo, lo_from_front), hi = first, last[0]
    form = _sf.sub(hi, lo)
    # An `int` variable in a bound (`x[i:i + 1]`, `R[s:s + len(z)]`, issue
    # 359) is assumed inside the axis, as for `x[m:]`, also where it
    # cancels out of the size. A constant width other than 1 is not:
    # `X[i:i + 32]` in a batching loop is clipped on the last batch, as
    # `X[:32]` may be, and only a 1 broadcasts where it is wrong.
    if not _form_has_unknown(form) and (_form_has_unknown(lo) or _form_has_unknown(hi)):
        if _sf.as_constant(form) not in (None, 1) or _never_positive(form):
            return None
    elif not _form_has_unknown(form):
        if (lo_from_front and not _fits_long_axis(lo)) or _never_positive(form):
            return None
    return _materialize_dim(ctx, "slice", dim, form)


def _bound_form(ctx: MethodContext | FunctionContext, expr: Expression | None, depth: int = 0) -> PolyForm | None:
    """A slice bound as a form, products of sizes included, else None.

    `_int_expr_dim` reads `+`, `-` and a literal factor; a bound with a
    product of two sizes (`k * m`, `(k + 1) * m`) is read here, with each
    operand read by `_int_expr_dim`.
    """
    from numty_plugin import _resolve_dim

    if expr is None or depth > 6:
        return None
    if isinstance(expr, OpExpr) and expr.op in ("+", "-", "*"):
        left, right = _bound_form(ctx, expr.left, depth + 1), _bound_form(ctx, expr.right, depth + 1)
        if left is None or right is None:
            return None
        if expr.op == "*":
            return _sf.mul(left, right)
        return _sf.add(left, right) if expr.op == "+" else _sf.sub(left, right)
    if isinstance(expr, UnaryExpr) and expr.op == "-":
        inner = _bound_form(ctx, expr.expr, depth + 1)
        return None if inner is None else _sf.neg(inner)
    dim = _int_expr_dim(ctx, expr)
    if dim is None:
        rvalue = _single_rvalue_of(ctx, expr) if isinstance(expr, NameExpr) else None
        return None if rvalue is None else _bound_form(ctx, rvalue, depth + 1)
    return _resolve_dim(dim)


def _product_slice(ctx: MethodContext | FunctionContext, dim: int, expr: SliceExpr) -> int | Type | None:
    """The size of `a[k * m:(k + 1) * m]`: the end less the start, else None (issue 359).

    The block idiom of a loop over `k`: both bounds hold the `int` loop
    variable times a size, which cancels from the difference. The rule is
    `_symbolic_slice`'s for a bound with an `int` variable in it: such a
    bound is assumed inside the axis, and a constant width other than 1
    gives no answer. A bound that is 0 or less counts from the end and is
    left to `_symbolic_slice`.
    """
    from numty_plugin import _materialize_dim

    if expr.begin_index is None or expr.end_index is None or expr.stride is not None:
        return None
    lo, hi = _bound_form(ctx, expr.begin_index), _bound_form(ctx, expr.end_index)
    if lo is None or hi is None:
        return None
    if any((_sf.as_constant(bound) or 0) < 0 for bound in (lo, hi)):
        return None
    if not any(_is_unknown_fullname(name) for name in (*_size_names(lo), *_size_names(hi))):
        return None
    form = _sf.sub(hi, lo)
    if _linear_coeffs(form) is None:
        # A product left in the width (`m` times a size): one such term,
        # with nothing subtracted.
        if len(form.terms) != 1 or form.terms[0][1] < 0:
            return None
        return _materialize_dim(ctx, "slice", dim, form)
    if _never_positive(form):
        return None  # an end before the start
    if not _form_has_unknown(form):
        if _sf.as_constant(form) not in (None, 1):
            return None
        if not _never_negative(form):
            return None
    return _materialize_dim(ctx, "slice", dim, form)


def _strided_count(ctx: MethodContext | FunctionContext, dim: int, size: int | Type, step: Type) -> int | Type | None:
    """The size of `a[::s]` for a step `s` that is a size, else None (issue 333).

    numpy takes `ceil(L / s)` items of an axis of size `L`. Two cases are
    exact over names: `L` a multiple of `s` (`L / s`), and `L = (s-1)**2`,
    where `ceil` is `s-1` for every `s >= 1`: the flat diagonal idiom
    `m.reshape(c, -1)[:, ::f + 1]` of an `(f, f)` block is `(c, f)`.
    """
    from numty_plugin import _materialize_dim, _resolve_dim

    whole, s = _resolve_dim(size), _resolve_dim(step)
    # A step of 0 raises, so a step over names is at least 1 where the call runs.
    if s is None or not _never_negative(s) or _form_has_unknown(s) or s == _sf.ZERO:
        return None
    if whole is None or _form_has_unknown(whole):
        return None
    quotient = _sf.exact_div(whole, s)
    if quotient is not None:
        return _materialize_dim(ctx, "slice", dim, quotient)
    less = _sf.sub(s, _sf.const(1))
    if _sf.mul(less, less) == whole:
        return _materialize_dim(ctx, "slice", dim, less)
    return None


def _tuple_targets(
    stmts: object, out: dict[int, list[AssignmentStmt]], aug: dict[int, list[OperatorAssignmentStmt]]
) -> None:
    """Collect the assignments with a tuple target, and the `x <op>= y` statements, by line, at any depth.

    A plain walk: mypy's compiled `TraverserVisitor` cannot be subclassed
    from a plugin. Statement bodies are reached through the attributes
    mypy's nodes keep them in (functions, classes, branches, loops,
    `with`, `try`, decorators).
    """
    if isinstance(stmts, Block):
        stmts = stmts.body
    if not isinstance(stmts, list):
        return
    for stmt in stmts:
        if isinstance(stmt, AssignmentStmt) and any(isinstance(lv, (TupleExpr, ListExpr)) for lv in stmt.lvalues):
            out.setdefault(stmt.line, []).append(stmt)
        if isinstance(stmt, OperatorAssignmentStmt):
            aug.setdefault(stmt.line, []).append(stmt)
        for attr in ("body", "else_body", "finally_body", "defs", "handlers", "bodies"):
            inner = getattr(stmt, attr, None)
            for block in inner if isinstance(inner, list) else [inner]:
                if isinstance(block, Block):
                    _tuple_targets(block, out, aug)
        func = getattr(stmt, "func", None)
        if func is not None and isinstance(getattr(func, "body", None), Block):
            _tuple_targets(func.body, out, aug)


_TARGETS: dict[
    int, tuple[object, dict[int, list[AssignmentStmt]], dict[int, list[OperatorAssignmentStmt]]]
] = {}


def _statements(
    ctx: object,
) -> tuple[dict[int, list[AssignmentStmt]], dict[int, list[OperatorAssignmentStmt]]] | None:
    """The tuple-target assignments and the `x <op>= y` statements of the checked file, by line."""
    tree = getattr(getattr(ctx, "api", None), "tree", None)
    if tree is None:
        return None
    cached = _TARGETS.get(id(tree))
    if cached is None or cached[0] is not tree:
        by_line: dict[int, list[AssignmentStmt]] = {}
        aug: dict[int, list[OperatorAssignmentStmt]] = {}
        _tuple_targets(getattr(tree, "defs", None), by_line, aug)
        cached = (tree, by_line, aug)
        _TARGETS[id(tree)] = cached
    return cached[1], cached[2]


def _augmented_target(ctx: object, expr: object) -> bool:
    """Whether `expr` is the `x <op> y` mypy checks for `x <op>= y` (issue 354).

    A target with no in-place method, such as a union of arrays, is
    checked as `x = x <op> y`: an `OpExpr` mypy makes, whose left operand
    is the statement's own target node.
    """
    if not isinstance(expr, OpExpr):
        return False
    found = _statements(ctx)
    if found is None:
        return False
    return any(stmt.lvalue is expr.left and stmt.rvalue is expr.right for stmt in found[1].get(expr.line, []))


def _tuple_target_value(ctx: object, node: object) -> Expression | None:
    """The value a tuple target gave a variable, from a display on the right (issue 333).

    `r, c = np.array([...]), np.arange(5)` gives `r` the first item, so
    `r` holds none of the positions `np.arange(5)` does. None when the
    variable was not bound by a tuple target, or the value is no display
    of as many items.
    """
    line = getattr(node, "line", 0) or 0
    found = _statements(ctx) if line > 0 else None
    if found is None:
        return None
    for stmt in found[0].get(line, []):
        rvalue = stmt.rvalue
        if not isinstance(rvalue, (TupleExpr, ListExpr)):
            continue
        for lv in stmt.lvalues:
            if not isinstance(lv, (TupleExpr, ListExpr)) or len(lv.items) != len(rvalue.items):
                continue
            if any(isinstance(i, StarExpr) for i in (*lv.items, *rvalue.items)):
                continue
            for target, value in zip(lv.items, rvalue.items):
                if isinstance(target, NameExpr) and target.node is node:
                    return value
    return None

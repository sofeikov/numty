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
from ._forms import (
    _LinForm, _MonoForm, _canon_div, _coeff_vars_to_form, _form_has_unknown, _form_mul, _is_unknown_fullname,
    _lin_add, _lin_scale,
)
from ._rules import AnyDim, Known, Unknown, _names, _sr
from ._types import _int_expr_dim, _rule_size

if TYPE_CHECKING:
    from mypy.plugin import FunctionContext, MethodContext


def _never_negative(form: _LinForm) -> bool:
    """A linear form that is at least 0 for all sizes: no negative coefficient or constant."""
    return form.const >= 0 and all(c >= 0 for _, c in form.coeffs)


def _fits_long_axis(form: _LinForm) -> bool:
    """At least 0 once the sizes are large enough, with no name subtracted.

    `M-1` qualifies (the "axis long enough" assumption `x[1:]` makes too);
    `M-N` does not (N may be the larger), nor does `-1`.
    """
    if any(c < 0 for _, c in form.coeffs):
        return False
    return form.const >= 0 or any(c > 0 for _, c in form.coeffs)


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
    mints an unknown.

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
    answer = _sr.slice_length(axis, slice(*bounds))
    if isinstance(answer, Unknown):
        start, stop, step = bounds
        meant = step in (None, 1) and (start is None or start >= 0) and (stop is None or stop < 0)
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

    `e - b`, with the axis size for a missing end and a negative literal
    counted from the end. This holds when the bounds are inside the
    axis; numpy clips them otherwise. So the answer is given when an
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
    if not isinstance(whole, _LinForm):
        return None

    def position(bound: object, missing: _LinForm) -> _LinForm | None:
        if bound == "missing":
            return missing
        if isinstance(bound, bool):
            return None
        if isinstance(bound, int):
            return _LinForm((), bound) if bound >= 0 else _lin_add(whole, _LinForm((), bound))
        if isinstance(bound, Type):
            form = _resolve_dim(bound)
            return form if isinstance(form, _LinForm) else None
        if isinstance(bound, _FromEnd):
            form = _resolve_dim(bound.dim)
            if not isinstance(form, _LinForm) or not _form_has_unknown(form):
                return None
            return _lin_add(whole, _lin_scale(form, -1))
        return None

    lo = position(begin, _LinForm((), 0))
    hi = position(end, whole)
    if lo is None or hi is None:
        return None
    form = _lin_add(hi, _lin_scale(lo, -1))
    # An `int` variable in a bound (`x[i:i + 1]`, `R[s:s + len(z)]`, issue
    # 359) is assumed inside the axis, as for `x[m:]`, also where it
    # cancels out of the size. A constant width other than 1 is not:
    # `X[i:i + 32]` in a batching loop is clipped on the last batch, as
    # `X[:32]` may be, and only a 1 broadcasts where it is wrong.
    if not _form_has_unknown(form) and (_form_has_unknown(lo) or _form_has_unknown(hi)):
        if not form.coeffs and form.const != 1:
            return None
    elif not _form_has_unknown(form):
        if not _fits_long_axis(lo) or (form.const <= 0 and all(c <= 0 for _, c in form.coeffs)):
            return None
    return _materialize_dim(ctx, "slice", dim, form)


_Poly = dict[tuple[str, ...], int]


def _bound_poly(ctx: MethodContext | FunctionContext, expr: Expression | None, depth: int = 0) -> _Poly | None:
    """A slice bound as a sum of products of sizes, `{names: coefficient}`, else None.

    `_int_expr_dim` reads a bound that is linear in its sizes; a bound
    with a product of two (`k * m`, `(k + 1) * m`) is a sum of products,
    which no size form holds, so it is read here term by term.
    """
    from numty_plugin import _resolve_dim

    if expr is None or depth > 6:
        return None
    if isinstance(expr, OpExpr) and expr.op in ("+", "-", "*"):
        left, right = _bound_poly(ctx, expr.left, depth + 1), _bound_poly(ctx, expr.right, depth + 1)
        if left is None or right is None:
            return None
        out: _Poly = {} if expr.op == "*" else dict(left)
        if expr.op == "*":
            for ka, ca in left.items():
                for kb, cb in right.items():
                    key = tuple(sorted(ka + kb))
                    out[key] = out.get(key, 0) + ca * cb
        else:
            for key, c in right.items():
                out[key] = out.get(key, 0) + (c if expr.op == "+" else -c)
        return {key: c for key, c in out.items() if c}
    if isinstance(expr, UnaryExpr) and expr.op == "-":
        inner = _bound_poly(ctx, expr.expr, depth + 1)
        return None if inner is None else {key: -c for key, c in inner.items()}
    dim = _int_expr_dim(ctx, expr)
    if dim is None:
        rvalue = _single_rvalue_of(ctx, expr) if isinstance(expr, NameExpr) else None
        return None if rvalue is None else _bound_poly(ctx, rvalue, depth + 1)
    if isinstance(dim, int):
        return {(): dim} if dim else {}
    form = _resolve_dim(dim)
    if isinstance(form, _LinForm):
        terms: _Poly = {(name,): c for name, c in form.coeffs}
        if form.const:
            terms[()] = form.const
        return terms
    if isinstance(form, _MonoForm):
        return {form.vars: form.coeff} if form.coeff else {}
    return None


def _product_slice(ctx: MethodContext | FunctionContext, dim: int, expr: SliceExpr) -> int | Type | None:
    """The size of `a[k * m:(k + 1) * m]`: the end less the start, else None (issue 359).

    The block idiom of a loop over `k`: both bounds hold the `int` loop
    variable times a size, which cancels from the difference. The rule is
    `_symbolic_slice`'s for a bound with an `int` variable in it: such a
    bound is assumed inside the axis, and a constant width other than 1
    gives no answer. A negative literal bound counts from the end and is
    left to `_symbolic_slice`.
    """
    from numty_plugin import _materialize_dim

    if expr.begin_index is None or expr.end_index is None or expr.stride is not None:
        return None
    lo, hi = _bound_poly(ctx, expr.begin_index), _bound_poly(ctx, expr.end_index)
    if lo is None or hi is None:
        return None
    if any(set(bound) == {()} and bound[()] < 0 for bound in (lo, hi)):
        return None
    if not any(_is_unknown_fullname(name) for key in (*lo, *hi) for name in key):
        return None
    diff = dict(hi)
    for key, c in lo.items():
        diff[key] = diff.get(key, 0) - c
    diff = {key: c for key, c in diff.items() if c}
    if any(len(key) > 1 for key in diff):
        if len(diff) != 1:
            return None
        ((names, coeff),) = diff.items()
        if coeff < 0:
            return None
        return _materialize_dim(ctx, "slice", dim, _coeff_vars_to_form(coeff, names))
    form = _LinForm(tuple(sorted((key[0], c) for key, c in diff.items() if key)), diff.get((), 0))
    if form.const <= 0 and all(c <= 0 for _, c in form.coeffs):
        return None  # an end before the start
    if not _form_has_unknown(form):
        if not form.coeffs and form.const != 1:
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
    if not isinstance(s, _LinForm) or not _never_negative(s) or _form_has_unknown(s) or s == _LinForm((), 0):
        return None
    if not isinstance(whole, (_LinForm, _MonoForm)) or _form_has_unknown(whole):
        return None
    quotient = _canon_div(whole, s)
    if quotient is not None:
        return _materialize_dim(ctx, "slice", dim, quotient)
    less = _lin_add(s, _LinForm((), -1))
    if _form_mul(less, less) == whole:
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

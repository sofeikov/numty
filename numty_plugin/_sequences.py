"""_sequences.py — what numty reads from a sequence built at runtime
(issue 333): the length of a list comprehension, and the item shape of a
sequence whose items are typed as a union of arrays. Also an array read
as a sequence: `len()`, `.size`, and its rows through `list()`, `iter()`,
`enumerate()` and `zip()` (issues 359, 361). Kept out of _builders.py,
_broadcast.py, _hooks.py and _indexing.py, which are near the 2000-line
limit.
Top-level imports go to earlier layers only (order in tests/test_layout.py,
_LAYERS).
"""
from __future__ import annotations

import ast

from mypy.nodes import (
    ARG_POS, CallExpr, Expression, ListComprehension, ListExpr, MemberExpr, NameExpr, OpExpr, StarExpr,
)
from mypy.plugin import AttributeContext, FunctionContext, MethodContext
from mypy.types import (
    CallableType, Instance, LiteralType, TupleType, Type, TypeVarType, UnionType, UnpackType, get_proper_type,
)
from shaperules import forms as _sf

from ._library import is_array_class as _is_array_class
from ._bindings import _value_of_rebound_name
from ._errors import NUMTY_SHAPE, _swallowed
from ._forms import _form_has_unknown, _is_unknown_fullname
from ._unknowns import _OWN_SIZE_MARK, _module_ast
from ._types import (
    _builder_fold_dim_expr, _dim_eq, _enum_member_count, _kept_name, _linear_product,
    _named_size, _ndarray_parts, _ndarray_type, _union_members,
)
from ._reshape import _all_positionals, _known_rank_parts, _promote_all


def _union_item_parts(
    ctx: FunctionContext | MethodContext, item: Type
) -> tuple[list[int | Type], Type] | None:
    """(dims, dtype) of a sequence's items typed as a union of arrays of one rank.

    `[l.ravel() for l in (W, b)]` holds `(H*N,)` and `(H,)` items: one
    rank, different sizes. An axis where the members differ keeps a
    name one of them has against an unknown (`_kept_name`), else is a
    plain `int` (on the joined axis the join makes it unknown anyway).
    None when a member has no known rank, the ranks differ, or the
    dtypes do not promote.
    """
    members = _union_members(item)
    if members is None:
        return None
    parts = [_ndarray_parts(m) or _known_rank_parts(m) for m in members]
    known = [p for p in parts if p is not None]
    if len(known) != len(parts) or len({len(dims) for dims, _ in known}) != 1:
        return None
    dtype = _promote_all(ctx, [d for _, d in known])
    if dtype is None:
        return None
    int_type = ctx.api.named_generic_type("builtins.int", [])
    dims = list(known[0][0])
    for other, _ in known[1:]:
        for i, d in enumerate(other):
            if not _dim_eq(dims[i], d):
                kept = _kept_name(dims[i], d)
                dims[i] = int_type if kept is None else kept
    return dims, dtype


def _comprehension_length(
    ctx: FunctionContext | MethodContext, expr: Expression | None
) -> int | Type | None:
    """The number of items of an unfiltered list comprehension, else None.

    One `for` and no `if`: the length is the length of what it runs over.
    `range(k)` with one argument, the rows of an array (its first size),
    `zip(...)` of sequences of one length, `enumerate(s)`, and a tuple or
    list display. Only a literal or a size over names counts: an `int`
    or an unknown is no better than the fresh unknown the caller makes.
    """
    if not isinstance(expr, ListComprehension):
        return None
    gen = expr.generator
    if len(gen.sequences) != 1 or any(gen.condlists) or gen.is_async[0]:
        return None
    try:
        length = _sequence_length(ctx, gen.sequences[0])
    except Exception:
        _swallowed(ctx, "_comprehension_length")
        return None
    if isinstance(length, int):
        return length if length >= 0 else None
    return length if length is not None and _named_size(length) else None


def _sequence_length(ctx: FunctionContext | MethodContext, seq: Expression) -> int | Type | None:
    """The length of a sequence a comprehension runs over, see _comprehension_length."""
    if isinstance(seq, ListExpr):
        return None if any(isinstance(i, StarExpr) for i in seq.items) else len(seq.items)
    if isinstance(seq, CallExpr) and isinstance(seq.callee, NameExpr) and seq.args:
        name = seq.callee.fullname
        if any(kind != ARG_POS for kind in seq.arg_kinds):
            return None
        if name == "builtins.range" and len(seq.args) in (1, 2):
            # `range(lags, nobs)` has `nobs - lags` items, read as the
            # formula `stop - start` (issue 359); like `np.arange(1, m + 1)`
            # the bounds are taken to be in order.
            span = seq.args[0] if len(seq.args) == 1 else OpExpr("-", seq.args[1], seq.args[0])
            size = _builder_fold_dim_expr(ctx, span, 0)
            if isinstance(size, int):
                return max(size, 0)
            if size is not None and not _may_be_positive(size):
                # `range(x.shape[0], 2)` is empty from N = 2 on; never `2-N`.
                return None
            return size
        if name == "builtins.enumerate" and len(seq.args) == 1:
            return _sequence_length(ctx, seq.args[0])
        if name == "builtins.zip":
            lengths = [_sequence_length(ctx, a) for a in seq.args]
            first = lengths[0]
            if first is None or any(n is None or not _dim_eq(first, n) for n in lengths[1:]):
                return None
            return first
        return None
    lookup = getattr(ctx.api, "lookup_type_or_none", None)
    tp = lookup(seq) if lookup is not None else None
    if tp is None:
        return None
    proper = get_proper_type(tp)
    if isinstance(proper, TupleType):
        if any(isinstance(get_proper_type(i), UnpackType) for i in proper.items):
            return None
        return len(proper.items)
    parts = _ndarray_parts(tp)
    if parts is None or not parts[0]:
        return None
    return parts[0][0]


def _may_be_positive(size: Type) -> bool:
    """Whether a size formula grows with one of its names (`N-2`, `?b-?a`; not `2-N`)."""
    from numty_plugin import _resolve_dim

    form = _resolve_dim(size)
    if form is None:
        return True
    return _sf.upper_bound(form) is None


def len_function_hook(ctx: FunctionContext) -> Type:
    pairs = _all_positionals(ctx)
    if len(pairs) != 1:
        return ctx.default_return_type
    int_fallback = ctx.api.named_generic_type("builtins.int", [])
    proper = get_proper_type(pairs[0][0])
    if isinstance(proper, CallableType):
        # An enum class arrives as its constructor; len() counts members.
        ret = get_proper_type(proper.ret_type)
        if isinstance(ret, Instance) and ret.type.is_enum:
            count = _enum_member_count(ret.type)
            if count is not None:
                return LiteralType(count, fallback=int_fallback)
            return ctx.default_return_type
    parts = _ndarray_parts(pairs[0][0])
    if parts is None:
        return ctx.default_return_type
    dims, _ = parts
    if not dims:
        ctx.api.fail("len() of unsized object", ctx.context, code=NUMTY_SHAPE)
        return ctx.default_return_type
    first = dims[0]
    if isinstance(first, TypeVarType):
        if first.fullname.startswith("__numty_unknown__.") and _OWN_SIZE_MARK not in first.fullname:
            # Unknown (data-dependent) lengths are plain ints: nothing
            # nameable is lost, and `k = len(masked); k = max(k, 1)`
            # checks (issue #62). Named dims stay exact, and so does a
            # size a call chose for a name of its return (`?K@14`, issue
            # 359): `len(d)` is what `d.shape[0]` is.
            return int_fallback
        if _value_of_rebound_name(ctx, ctx.context):
            # `n = len(d)` with `n //= 2` later: mypy types `n` from this
            # line, so a size would refuse the rebinding.
            return int_fallback
        return first
    if not isinstance(first, int):
        return ctx.default_return_type
    # Same widening form as .shape items (issue #62): fresh locals get
    # plain int (`k = len(x); k -= 1`), direct uses still read the value.
    return int_fallback.copy_modified(
        last_known_value=LiteralType(first, fallback=int_fallback)
    )


def size_attribute_hook(ctx: AttributeContext) -> Type:
    """`x.size`: the product of the axes, as `len(x)` is the first (issue 359).

    A literal total is `int` carrying its value, the form `.shape` items
    take (issue #62); a total over names is the size it spells (`S` for
    `(S,)`, `C*K` for `(C, K)`). Anything else stays `int`, as does the
    value of a local that is bound again (`total = x.size; total += 1`).
    """
    from numty_plugin import _materialize_dim

    try:
        parts = _ndarray_parts(ctx.type)
        if parts is None:
            return ctx.default_attr_type
        if _value_of_rebound_name(ctx, ctx.context):
            # `total = x.size` with `total += y.size` later stays `int`.
            return ctx.default_attr_type
        dims = parts[0]
        int_fallback = ctx.api.named_generic_type("builtins.int", [])
        if all(isinstance(d, int) for d in dims):
            total = 1
            for d in dims:
                assert isinstance(d, int)
                total *= d
            return int_fallback.copy_modified(last_known_value=LiteralType(total, fallback=int_fallback))
        if len(dims) == 1 and isinstance(dims[0], TypeVarType):
            first = dims[0]
            # A selection count stays `int`, as for `len()`.
            if _is_unknown_fullname(first.fullname) and _OWN_SIZE_MARK not in first.fullname:
                return ctx.default_attr_type
            return first
        form = _linear_product(dims)
        if form is None or _form_has_unknown(form):
            return ctx.default_attr_type
        dim = _materialize_dim(ctx, "size", 0, form)
        if isinstance(dim, int):
            return int_fallback.copy_modified(last_known_value=LiteralType(dim, fallback=int_fallback))
        return dim
    except Exception:
        _swallowed(ctx, "size_attribute_hook")
        return ctx.default_attr_type


def _row_type(ctx: FunctionContext | MethodContext, tp: Type) -> Type | None:
    """The type of one item of an array of rank 2 or more, else None."""
    parts = _ndarray_parts(tp) or _known_rank_parts(tp)
    if parts is None or len(parts[0]) < 2:
        return None
    dims, dtype = parts
    return _ndarray_type(ctx, list(dims[1:]), dtype)


def rows_function_hook(ctx: FunctionContext) -> Type:
    """`list(m)`, `iter(m)`, `enumerate(m)`, `zip(m, w)` over an array's rows (issue 361).

    mypy reads these through the stubs' `__iter__`, not through the
    `for` hook (`iter_method_hook`), so the rows were rank-less arrays.
    The item an array argument gives is its row, as in a plain `for`.
    """
    default = ctx.default_return_type
    try:
        proper = get_proper_type(default)
        if not isinstance(proper, Instance) or len(proper.args) != 1:
            return default
        actuals = [
            (kind, tp) for kinds, tps in zip(ctx.arg_kinds, ctx.arg_types) for kind, tp in zip(kinds, tps)
        ]
        if not actuals or any(kind != ARG_POS for kind, _ in actuals):
            return default
        item = get_proper_type(proper.args[0])
        if proper.type.fullname == "builtins.zip":
            if not isinstance(item, TupleType) or len(item.items) != len(actuals):
                return default
            rows = [_row_type(ctx, tp) for _, tp in actuals]
            if all(row is None for row in rows):
                return default
            items = [old if row is None else row for old, row in zip(item.items, rows)]
            return proper.copy_modified(args=[item.copy_modified(items=items)])
        row = _row_type(ctx, actuals[0][1])
        if row is None:
            return default
        return proper.copy_modified(args=[row])
    except Exception:
        _swallowed(ctx, "rows_function_hook")
        return default



# Per module: the `.ndim` attributes that are one side of a single `==`
# or `!=` against an int literal, by their span, with the literals.
_NDIM_TESTS: dict[str, tuple[ast.Module, dict[tuple[int, int, int, int], frozenset[int]]]] = {}


def _int_constant(node: ast.expr) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    return None


def _ndim_tests(path: str) -> dict[tuple[int, int, int, int], frozenset[int]]:
    mod = _module_ast(path)
    if mod is None:
        return {}
    hit = _NDIM_TESTS.get(path)
    if hit is not None and hit[0] is mod:
        return hit[1]
    found: dict[tuple[int, int, int, int], set[int]] = {}
    for node in ast.walk(mod):
        if not isinstance(node, ast.Compare) or len(node.ops) != 1 or not isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
            continue
        for side, other in ((node.left, node.comparators[0]), (node.comparators[0], node.left)):
            value = _int_constant(other)
            if value is None or not isinstance(side, ast.Attribute) or side.attr != "ndim":
                continue
            if side.end_lineno is None or side.end_col_offset is None:
                continue
            key = (side.lineno, side.col_offset, side.end_lineno, side.end_col_offset)
            found.setdefault(key, set()).add(value)
    tests = {key: frozenset(values) for key, values in found.items()}
    _NDIM_TESTS[path] = (mod, tests)
    return tests


def _fixed_rank(tp: Type) -> int | None:
    """The rank of an array type whose shape is a tuple of known length (0 for a numpy scalar), else None."""
    proper = get_proper_type(tp)
    if not isinstance(proper, Instance):
        return None
    if not _is_array_class(proper.type.fullname):
        return 0 if proper.type.has_base("numpy.generic") else None
    if len(proper.args) != 2:
        return None
    shape = get_proper_type(proper.args[0])
    if not isinstance(shape, TupleType) or any(isinstance(item, UnpackType) for item in shape.items):
        return None
    return len(shape.items)


def _ndim_compared(ctx: AttributeContext, expr: MemberExpr) -> frozenset[int]:
    """The int literals `expr` (an `.ndim`) is compared with by `==` or `!=`, else empty."""
    path = getattr(getattr(ctx.api, "tree", None), "path", None)
    if not isinstance(path, str) or expr.end_line is None or expr.end_column is None:
        return frozenset()
    return _ndim_tests(path).get((expr.line, expr.column, expr.end_line, expr.end_column), frozenset())


# numpy's limit on the number of axes (NPY_MAXDIMS, 64 since numpy 2).
_MAX_RANK = 64


def ndim_attribute_hook(ctx: AttributeContext) -> Type:
    """`x.ndim` as the literal rank, so that mypy narrows a union of ranks on it (issues 354, 414).

    mypy narrows a union on a member's literal type (`if x.kind ==
    "a":`): in the branch of `if x.ndim == 1:` with `x: F64[N] | F64[P,
    N]`, `x` is `F64[N]`, and in the other branch `F64[P, N]`. mypy
    takes the member's `.ndim` again for each member of the union, with
    the receiver as the context: there a member of fixed rank gives its
    rank as a literal, and an array of unknown rank `int`, which every
    test keeps.

    Where the code reads `x.ndim` itself, the literals are given only
    for `x.ndim == c` or `x.ndim != c`, `x` a union of arrays (numpy
    scalars count as rank 0) of which at least one has a fixed rank and
    not all the same one, and `c` a rank a member may have. An array of
    unknown rank may have any rank up to numpy's limit: its literals are
    0 to 64. Elsewhere a literal would be the type of a local (`n =
    x.ndim; n -= 1` refused), a test against a rank no member has would
    be a non-overlapping comparison under `--strict-equality`, and the
    branch of `if x.ndim == 2:` with `x: F64[N]` would be unreachable,
    so not checked.
    """
    try:
        int_type = ctx.api.named_generic_type("builtins.int", [])
        expr = ctx.context
        if not (isinstance(expr, MemberExpr) and expr.name == "ndim"):
            rank = _fixed_rank(ctx.type)
            return ctx.default_attr_type if rank is None else LiteralType(rank, fallback=int_type)
        lookup = getattr(ctx.api, "lookup_type_or_none", None)
        whole = lookup(expr.expr) if callable(lookup) else None
        proper = get_proper_type(whole if whole is not None else ctx.type)
        if not isinstance(proper, UnionType):
            return ctx.default_attr_type
        any_rank = frozenset(range(_MAX_RANK + 1))
        sets: list[frozenset[int]] = []
        for item in proper.items:
            rank = _fixed_rank(item)
            member = get_proper_type(item)
            if rank is not None:
                sets.append(frozenset({rank}))
            elif isinstance(member, Instance) and _is_array_class(member.type.fullname):
                sets.append(any_rank)
            else:
                return ctx.default_attr_type
        possible = frozenset().union(*sets)
        if any_rank in sets and len(sets) == sets.count(any_rank) or len(set(sets)) < 2:
            return ctx.default_attr_type
        if not possible & _ndim_compared(ctx, expr):
            return ctx.default_attr_type
        return UnionType.make_union([LiteralType(rank, fallback=int_type) for rank in sorted(possible)])
    except Exception:
        _swallowed(ctx, "ndim_attribute_hook")
        return ctx.default_attr_type

"""_sequences.py — what numty reads from a sequence built at runtime
(issue 333): the length of a list comprehension, and the item shape of a
sequence whose items are typed as a union of arrays. Also an array read
as a sequence: `len()`, `.size`, and its rows through `list()`, `iter()`,
`enumerate()` and `zip()` (issues 359, 361). Also the length of a list local
(a comprehension, appends in a loop) and `list(x.shape)` as a shape
(issue 581). Kept out of _builders.py,
_broadcast.py, _hooks.py and _indexing.py, which are near the 2000-line
limit.
Top-level imports go to earlier layers only (order in tests/test_layout.py,
_LAYERS).
"""
from __future__ import annotations

import ast

from mypy.nodes import (
    ARG_POS, CallExpr, Expression, GlobalDecl, ListComprehension, ListExpr, MemberExpr, NameExpr, NonlocalDecl, OpExpr,
    RefExpr, StarExpr, Statement, TupleExpr, Var,
)
from mypy.plugin import AttributeContext, FunctionContext, FunctionSigContext, MethodContext
from mypy.types import (
    AnyType, CallableType, Instance, LiteralType, TupleType, Type, TypeOfAny, TypeVarType, UnionType, UnpackType,
    get_proper_type,
)
from shaperules import forms as _sf

from ._library import LIB, NAMESPACE_FULLNAME, is_array_class as _is_array_class
from ._limits import MAX_RANK
from ._bindings import (
    _enclosing_func, _names_of, _single_rvalue, _single_rvalue_of, _value_of_rebound_name, _walk_nodes,
)
from ._errors import NUMTY_SHAPE, _swallowed
from ._forms import _form_has_unknown, _is_unknown_fullname
from ._memo import expression_type
from ._rules import Known, _sr
from ._unknowns import _OWN_SIZE_MARK, _module_ast
from ._types import (
    _builder_fold_dim_expr, _dim_eq, _enum_member_count, _is_extreme_call, _kept_name, _linear_product,
    _named_size, _ndarray_parts, _ndarray_type, _union_members, _union_results,
    DTYPE_FULLNAME, INT_FULLNAME, _dim_add2, _dim_value, _fold_int, _int_value,
)
from ._reshape import (
    _all_positionals, _dtype_fullname, _known_rank_parts, _promote_all, _scalar_of_dtype,
)


_JOIN_FAMILY_RANK = {
    "numpy.bool": 0,
    "numpy.integer": 1,
    "numpy.floating": 2,
    "numpy.complexfloating": 3,
}


def _without_empty(items: list[tuple[list[int | Type], Type]]) -> list[tuple[list[int | Type], Type]]:
    """The items a join puts together: the ones of shape `(0,)` left out where the library takes no notice of them.

    torch takes `torch.empty(0)` beside tensors of any rank in `cat` and
    `hstack`, and joins the others. numpy, JAX and MLX refuse the ranks.
    The dtype is still the common one of every item.
    """
    rest = [item for item in items if list(item[0]) != [0]]
    if not rest or len(rest) == len(items) or not isinstance(_sr.concatenate([(0,), (1, 1)], 0), Known):
        return items
    return rest


def _promote_join_dtypes(ctx: FunctionContext | MethodContext, dtypes: list[Type]) -> Type:
    """Promote join item dtypes including family heads (`Integer`, `Floating`), falling back to `dtype[Any]`."""
    exact = _promote_all(ctx, dtypes)
    if exact is not None:
        return exact
    any_dt = (
        AnyType(TypeOfAny.explicit)
        if LIB.other
        else ctx.api.named_generic_type(DTYPE_FULLNAME, [AnyType(TypeOfAny.explicit)])
    )
    entries: list[tuple[int, str | None, Type, bool]] = []
    for dt in dtypes:
        proper = get_proper_type(dt)
        if not (isinstance(proper, Instance) and proper.type.fullname == DTYPE_FULLNAME and proper.args):
            return any_dt
        elem = get_proper_type(proper.args[0])
        if isinstance(elem, TypeVarType):
            elem = get_proper_type(elem.upper_bound)
        if not isinstance(elem, Instance):
            return any_dt
        rank = next((_JOIN_FAMILY_RANK[b.fullname] for b in elem.type.mro if b.fullname in _JOIN_FAMILY_RANK), None)
        if rank is None:
            return any_dt
        name = _dtype_fullname(dt)
        is_any_float = (
            elem.type.fullname == "numpy.floating"
            and bool(elem.args)
            and isinstance(get_proper_type(elem.args[0]), AnyType)
        )
        entries.append((rank, name, dt, is_any_float))
    if not entries:
        return any_dt
    top_rank = max(r for r, _, _, _ in entries)
    tops = [(name, dt, is_af) for r, name, dt, is_af in entries if r == top_rank]
    if top_rank == 2:
        if all(name == "numpy.float64" for name, _, _ in tops):
            return tops[0][1]
        if all(name in ("numpy.float16", "numpy.float32", "numpy.float64") or is_af for name, _, is_af in tops):
            for _, dt, is_af in tops:
                if is_af:
                    return dt
            return ctx.api.named_generic_type(
                DTYPE_FULLNAME,
                [ctx.api.named_generic_type("numpy.floating", [AnyType(TypeOfAny.explicit)])],
            )
        return any_dt
    if top_rank == 3:
        narrow_floats = all(
            name in ("numpy.float16", "numpy.float32", "numpy.float64")
            for r, name, _, _ in entries
            if r == 2
        )
        if narrow_floats and all(name == "numpy.complex128" for name, _, _ in tops):
            return tops[0][1]
        return any_dt
    if len(tops) == 1 and all(r == 0 for r, _, _, _ in entries if r < top_rank):
        return tops[0][1]
    return any_dt


def _union_item_parts(
    ctx: FunctionContext | MethodContext, item: Type
) -> tuple[list[int | Type], Type] | None:
    """(dims, dtype) of a sequence's items typed as a union of arrays of one rank.

    `[l.ravel() for l in (W, b)]` holds `(H*N,)` and `(H,)` items: one
    rank, different sizes. An axis where the members differ keeps a
    name one of them has against an unknown (`_kept_name`), else is a
    plain `int` (on the joined axis the join makes it unknown anyway).
    None when a member has no known rank or the ranks differ.
    """
    members = _union_members(item)
    if members is None:
        return None
    parts = [_ndarray_parts(m) or _known_rank_parts(m) for m in members]
    known = [p for p in parts if p is not None]
    if len(known) != len(parts) or len({len(dims) for dims, _ in known}) != 1:
        return None
    dtype = _promote_join_dtypes(ctx, [d for _, d in known])
    int_type = ctx.api.named_generic_type("builtins.int", [])
    dims = list(known[0][0])
    for other, _ in known[1:]:
        for i, d in enumerate(other):
            if not _dim_eq(dims[i], d):
                kept = _kept_name(dims[i], d)
                dims[i] = int_type if kept is None else kept
    return dims, dtype


# `jnp.gradient` of a matrix returns a list of two arrays. The list type
# of its result holds the count under this name. The type of a list that
# grew has it too, so it is read through `listed_count` only.
_COUNT = "__numty_count"


def with_count(tp: Instance, count: int, plain_int: Instance) -> Instance:
    """The type of a list that holds `count` items when it is made."""
    return tp.copy_with_extra_attr(_COUNT, LiteralType(count, fallback=plain_int))


def _made_with(tp: Type | None) -> int | None:
    proper = get_proper_type(tp)
    if not isinstance(proper, Instance) or proper.type.fullname != "builtins.list" or proper.extra_attrs is None:
        return None
    count = proper.extra_attrs.attrs.get(_COUNT)
    return count.value if isinstance(count, LiteralType) and isinstance(count.value, int) else None


def _makes_list(expr: Expression | None) -> bool:
    return (
        isinstance(expr, CallExpr)
        and isinstance(expr.callee, RefExpr)
        and expr.callee.fullname.rpartition(".")[2] == "gradient"
    )


def listed_count(ctx: FunctionContext | MethodContext, tp: Type | None, expr: Expression | None) -> int | None:
    """The number of items of a list `with_count` made, else None.

    `expr` is the call, or a name each of whose values is such a call
    with that count and whose uses keep the length (`_list_uses`).
    """
    count = _made_with(tp)
    if count is None or _makes_list(expr):
        return count
    if not isinstance(expr, NameExpr) or not isinstance(expr.node, Var):
        return None
    try:
        scope = _enclosing_func(ctx, getattr(expr, "line", 0) or 0)[1] or getattr(ctx.api, "tree", None)
        names = _names_of(scope)
        values = names.values.get(expr.name, [])
        lookup = getattr(ctx.api, "lookup_type_or_none", lambda value: None)
        if not values or names.deep[expr.name] != len(values):
            return None
        if any(not _makes_list(value) or _made_with(lookup(value)) not in (None, count) for value in values):
            return None
        if any(isinstance(node, (GlobalDecl, NonlocalDecl)) and expr.name in node.names
               for node in _walk_nodes(_body_of(scope))):
            return None
        uses = _list_uses(scope, expr.node)
        return None if uses is None or uses[1] else count
    except Exception:
        _swallowed(ctx, "listed_count")
        return None


def _comprehension_length(
    ctx: FunctionContext | MethodContext, expr: Expression | None
) -> int | Type | None:
    """The number of items of an unfiltered list comprehension, else None.

    One `for` and no `if`: the length is the length of what it runs over.
    `range(k)` with one argument, the rows of an array (its first size,
    `for r in xp.unstack(x)` included),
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
    if isinstance(proper, Instance) and proper.type.fullname == "builtins.tuple":
        value = _single_rvalue_of(ctx, seq) if isinstance(seq, NameExpr) else seq
        return _unstacked_size(ctx, value)
    if isinstance(proper, TupleType):
        if any(isinstance(get_proper_type(i), UnpackType) for i in proper.items):
            return None
        return len(proper.items)
    parts = _ndarray_parts(tp)
    if parts is None or not parts[0]:
        return listed_count(ctx, tp, seq)
    return parts[0][0]


def _unstacked_size(ctx: FunctionContext | MethodContext, call: Expression | None) -> int | Type | None:
    """The size of the axis `np.unstack(x, axis=0)` or `xp.unstack(x)` runs over: its tuple holds no length."""
    if not isinstance(call, CallExpr) or not isinstance(call.callee, MemberExpr) or call.callee.name != "unstack":
        return None
    if call.arg_names not in ([None], [None, "axis"]) or call.arg_kinds[0] != ARG_POS:
        return None
    lookup = getattr(ctx.api, "lookup_type_or_none", lambda expr: None)
    owner = get_proper_type(lookup(call.callee.expr))
    portable = isinstance(owner, Instance) and owner.type.fullname == NAMESPACE_FULLNAME
    if not portable and not call.callee.fullname.startswith(("numpy.", "jax.", "array_api_strict.")):
        return None
    array, given = lookup(call.args[0]), lookup(call.args[-1])
    parts = _ndarray_parts(array) if array is not None else None
    axis = 0 if len(call.args) == 1 else _int_value(given) if given is not None else None
    if parts is None or axis is None or not -len(parts[0]) <= axis < len(parts[0]):
        return None
    return parts[0][axis]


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
    """The type of one item of an array (or union of arrays) of rank 2 or more, else None."""
    members = _union_members(tp)
    if members is not None:
        rows: list[Type] = []
        for member in members:
            parts = _ndarray_parts(member) or _known_rank_parts(member)
            if parts is None or not parts[0]:
                return None
            dims, dtype = parts
            if len(dims) >= 2:
                rows.append(_ndarray_type(ctx, list(dims[1:]), dtype))
            else:
                scalar = _scalar_of_dtype(dtype)
                if scalar is None:
                    return None
                rows.append(scalar)
        return _union_results(rows)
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
        if not actuals or actuals[0][0] != ARG_POS:
            return default
        pos_actuals = [tp for kind, tp in actuals if kind == ARG_POS]
        item = get_proper_type(proper.args[0])
        if proper.type.fullname == "builtins.zip":
            if not isinstance(item, TupleType) or len(item.items) != len(pos_actuals):
                return default
            rows = [_row_type(ctx, tp) for tp in pos_actuals]
            if all(row is None for row in rows):
                return default
            items = [old if row is None else row for old, row in zip(item.items, rows)]
            return proper.copy_modified(args=[item.copy_modified(items=items)])
        row = _row_type(ctx, pos_actuals[0])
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
    unknown rank may have any rank up to MAX_RANK: its literals are
    0 to MAX_RANK. Elsewhere a literal would be the type of a local (`n =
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
        any_rank = frozenset(range(MAX_RANK + 1))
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


def _list_call_arg(expr: Expression | None) -> Expression | None:
    """`t` of `list(t)`, else None."""
    if (
        isinstance(expr, CallExpr)
        and isinstance(expr.callee, NameExpr)
        and expr.callee.fullname == "builtins.list"
        and len(expr.args) == 1
        and expr.arg_kinds == [ARG_POS]
    ):
        return expr.args[0]
    return None


def _list_of_shape(ctx: FunctionContext | MethodContext, expr: Expression | None) -> list[int | Type] | None:
    """The sizes of `list(x.shape)` given as a shape, else None (issue 581).

    The padding idiom of scipy.signal copies a shape, changes one axis
    and builds an array of it (`pad_shape = list(x.shape)`, `pad_shape[-1]
    = n`, `np.zeros(pad_shape)`): the list has the length of the tuple.
    Through a local bound once, whose only uses are items (read or
    written at a literal or runtime index) and arguments: a written
    position is an `int`, as the write may come first, and a runtime
    index makes every position one. Any other use (`.append`, `del`,
    `+=`, an alias) may change the length: None.
    """
    arg = _list_call_arg(expr)
    if arg is not None:
        return _tuple_sizes(ctx, arg)
    if not isinstance(expr, NameExpr) or not isinstance(expr.node, Var):
        return None
    try:
        use_line = getattr(expr, "line", 0) or getattr(ctx.context, "line", 0) or 0
        func_node = _enclosing_func(ctx, use_line)[1]
        if func_node is None:
            return None
        arg = _list_call_arg(_single_rvalue(func_node, expr.name))
        if arg is None:
            return None
        sizes = _tuple_sizes(ctx, arg)
        written = _written_items(func_node, expr.node)
        if sizes is None or written is None:
            return None
        plain = ctx.api.named_generic_type(INT_FULLNAME, [])
        rank = len(sizes)
        for index in written:
            if index is None:
                return [plain] * rank if rank else None
            if not -rank <= index < rank:
                return None
            sizes[index % rank] = plain
        return sizes
    except Exception:
        _swallowed(ctx, "_list_of_shape")
        return None


def _tuple_sizes(ctx: FunctionContext | MethodContext, arg: Expression) -> list[int | Type] | None:
    """The sizes of a shape tuple expression (`x.shape`) of fixed length, else None."""
    with ctx.api.msg.filter_errors():
        tp = expression_type(ctx.api, arg)
    proper = get_proper_type(tp)
    if not isinstance(proper, TupleType):
        return None
    sizes: list[int | Type] = []
    for item in proper.items:
        if isinstance(item, UnpackType):
            return None
        dim = _dim_value(item)
        if dim is None:
            plain = get_proper_type(item)
            if not (isinstance(plain, Instance) and plain.type.fullname == INT_FULLNAME):
                return None
            dim = plain.copy_modified(last_known_value=None)
        sizes.append(dim)
    return sizes


def _written_items(func_node: object, var: Var) -> list[int | None] | None:
    """The indexes written in a list local (None for a runtime one), else None for a use that may resize it."""
    uses = _list_uses(func_node, var)
    return None if uses is None or uses[1] else uses[0]


def _body_of(scope: object) -> object:
    """What `_walk_nodes` reads of a function, or of a module."""
    return getattr(scope, "body", None) or getattr(scope, "defs", None)


def _list_uses(func_node: object, var: Var) -> tuple[list[int | None], list[Statement]] | None:
    """How a list local is used: the indexes written (None for a runtime one) and the `v.append(...)` statements.

    None for any other use that may change its length or let other code
    change it (another method, `del`, `+=`, a slice write, an alias, a
    rebinding). Reading an item, unpacking it, iterating over it and
    passing it to a call keep it. An item written anywhere a target can be (`v[i] = `,
    `v[i] += `, `a, v[i] = `, `for v[i] in`, `with ... as v[i]`, a
    comprehension's target) is a write.
    """
    from mypy.nodes import ExpressionStmt as _ExpressionStmt
    from mypy.nodes import ForStmt as _ForStmt
    from mypy.nodes import GeneratorExpr as _GeneratorExpr
    from mypy.nodes import AssignmentStmt as _AssignmentStmt
    from mypy.nodes import IndexExpr as _IndexExpr
    from mypy.nodes import SliceExpr as _SliceExpr

    def ours(node: object) -> bool:
        return isinstance(node, NameExpr) and node.node is var

    seen = fine = 0
    written: list[int | None] = []
    appends: list[Statement] = []
    for node in _walk_nodes(_body_of(func_node)):
        for target, binding in _store_targets(node):
            if ours(target):
                if not binding:
                    return None
                # The one binding (`_single_rvalue` checked it).
                fine += 1
            elif isinstance(target, _IndexExpr) and ours(target.base):
                if binding is None or isinstance(target.index, _SliceExpr):
                    return None
                written.append(_fold_int(target.index))
        if ours(node):
            seen += 1
        elif isinstance(node, _IndexExpr) and ours(node.base):
            # A read, or a write `_store_targets` took above.
            fine += 1
        elif isinstance(node, CallExpr):
            fine += sum(1 for arg in node.args if ours(arg))
        elif isinstance(node, _ForStmt) and ours(node.expr):
            fine += 1
        elif isinstance(node, _AssignmentStmt) and ours(node.rvalue):
            # `a, b = v` reads the items, and `w = v` is an alias.
            fine += all(isinstance(target, (TupleExpr, ListExpr)) for target in node.lvalues)
        elif isinstance(node, _GeneratorExpr):
            fine += sum(1 for seq in node.sequences if ours(seq))
        elif (
            isinstance(node, _ExpressionStmt)
            and isinstance(node.expr, CallExpr)
            and isinstance(node.expr.callee, MemberExpr)
            and node.expr.callee.name == "append"
            and ours(node.expr.callee.expr)
            and node.expr.arg_kinds == [ARG_POS]
        ):
            fine += 1
            appends.append(node)
    return (written, appends) if seen == fine else None


def _store_targets(node: object) -> list[tuple[Expression, bool | None]]:
    """The targets a node stores to, unpacked: True for a plain `=`, False for any other store, None for `del`."""
    from mypy.nodes import AssignmentStmt as _AssignmentStmt
    from mypy.nodes import DelStmt as _DelStmt
    from mypy.nodes import DictionaryComprehension as _DictionaryComprehension
    from mypy.nodes import ForStmt as _ForStmt
    from mypy.nodes import GeneratorExpr as _GeneratorExpr
    from mypy.nodes import OperatorAssignmentStmt as _OperatorAssignmentStmt
    from mypy.nodes import TupleExpr as _TupleExpr
    from mypy.nodes import WithStmt as _WithStmt

    found: list[tuple[Expression, bool | None]] = []

    def add(target: Expression | None, binding: bool | None) -> None:
        if isinstance(target, (_TupleExpr, ListExpr)):
            for item in target.items:
                add(item, binding)
        elif isinstance(target, StarExpr):
            add(target.expr, binding)
        elif target is not None:
            found.append((target, binding))

    if isinstance(node, _AssignmentStmt):
        for lvalue in node.lvalues:
            add(lvalue, True)
    elif isinstance(node, _OperatorAssignmentStmt):
        add(node.lvalue, False)
    elif isinstance(node, _DelStmt):
        add(node.expr, None)
    elif isinstance(node, _ForStmt):
        add(node.index, False)
    elif isinstance(node, _WithStmt):
        for target in node.target:
            add(target, False)
    elif isinstance(node, (_GeneratorExpr, _DictionaryComprehension)):
        for index in node.indices:
            add(index, False)
    return found


def _local_list_expr(
    ctx: FunctionContext | MethodContext | FunctionSigContext, expr: Expression | None
) -> ListExpr | None:
    """The `ListExpr` of an unannotated local bound once and never resized, else None (issue #590)."""
    if not isinstance(expr, NameExpr) or not isinstance(expr.node, Var) or not expr.node.is_inferred:
        return None
    try:
        use_line = getattr(expr, "line", 0) or getattr(ctx.context, "line", 0) or 0
        func_node = _enclosing_func(ctx, use_line)[1]
        rvalue = _single_rvalue(func_node, expr.name) if func_node is not None else None
        if not isinstance(rvalue, ListExpr) or not rvalue.items or any(isinstance(i, StarExpr) for i in rvalue.items):
            return None
        uses = _list_uses(func_node, expr.node)
        if uses is None or uses[0] or uses[1]:
            return None
        return rvalue
    except Exception:
        _swallowed(ctx, "_local_list_expr")
        return None


def _known_length(length: int | Type | None) -> int | Type | None:
    """A length worth more than a fresh unknown: a literal or a size over names (see _comprehension_length)."""
    if isinstance(length, int):
        return length if length >= 0 else None
    return length if length is not None and _named_size(length) else None


def _list_length(ctx: FunctionContext | MethodContext, expr: Expression | None) -> int | Type | None:
    """The number of items of a list given to a join or to `np.array`, else None.

    An unfiltered comprehension (`_comprehension_length`), also through a
    local bound once to it whose uses keep its length (issue 581:
    `blocks = [c[i] * 2.0 for i in range(p)]`, then `np.stack(blocks)`).
    And a local bound to `[]` whose one `append` runs once per pass of a
    `for` loop: the loop is in the function's own body after the
    binding, the `append` is a statement of the loop's body, the body
    has no `break` or `continue`, and the list is read after the loop
    (statsmodels' `for lag in range(nlags + 1): result.append(...)`).
    """
    direct = _comprehension_length(ctx, expr)
    if direct is None:
        list_arg = _list_call_arg(expr)
        if list_arg is not None:
            direct = _known_length(_sequence_length(ctx, list_arg))
    sides = _list_sum_sides(expr)
    if sides is not None:
        lengths = [_list_length(ctx, side) for side in sides]
        if lengths[0] is None or lengths[1] is None:
            return None
        if isinstance(lengths[0], int) and isinstance(lengths[1], int):
            return lengths[0] + lengths[1]
        return _known_length(_dim_add2(ctx, "list", 0, lengths[0], lengths[1]))
    if direct is not None or not isinstance(expr, NameExpr) or not isinstance(expr.node, Var):
        return direct
    try:
        use_line = getattr(expr, "line", 0) or getattr(ctx.context, "line", 0) or 0
        func_node = _enclosing_func(ctx, use_line)[1]
        rvalue = _single_rvalue(func_node, expr.name) if func_node is not None else None
        uses = _list_uses(func_node, expr.node) if rvalue is not None else None
        list_arg = _list_call_arg(rvalue) if rvalue is not None else None
        if uses is None or (uses[0] and not isinstance(rvalue, ListComprehension) and list_arg is None):
            return None
        if isinstance(rvalue, ListComprehension):
            return _comprehension_length(ctx, rvalue) if not uses[1] else None
        if list_arg is not None:
            return _known_length(_sequence_length(ctx, list_arg)) if not uses[1] else None
        if not isinstance(rvalue, ListExpr) or rvalue.items or len(uses[1]) != 1:
            return None
        return _appended_length(ctx, func_node, rvalue, uses[1][0], use_line)
    except Exception:
        _swallowed(ctx, "_list_length")
        return None


def _appended_length(
    ctx: FunctionContext | MethodContext, func_node: object, empty: Expression, append: Statement, use_line: int
) -> int | Type | None:
    """The passes of the `for` loop whose body holds `append`, see `_list_length`, else None."""
    from mypy.nodes import AssignmentStmt as _AssignmentStmt
    from mypy.nodes import BreakStmt as _BreakStmt
    from mypy.nodes import ContinueStmt as _ContinueStmt
    from mypy.nodes import ForStmt as _ForStmt

    body = getattr(getattr(func_node, "body", None), "body", None) or []
    bound = next(
        (k for k, stmt in enumerate(body) if isinstance(stmt, _AssignmentStmt) and stmt.rvalue is empty), None
    )
    if bound is None:
        return None
    for stmt in body[bound + 1 :]:
        if not isinstance(stmt, _ForStmt) or append not in stmt.body.body:
            continue
        if stmt.is_async or (stmt.end_line or stmt.line) >= use_line:
            return None
        if any(isinstance(node, (_BreakStmt, _ContinueStmt)) for node in _walk_nodes(stmt.body)):
            return None
        return _known_length(_sequence_length(ctx, stmt.expr))
    return None


def _list_sum_sides(expr: Expression | None) -> tuple[Expression, Expression] | None:
    """The two sides of `a + b` where each is a list comprehension, a name or an attribute, else None."""
    if not isinstance(expr, OpExpr) or expr.op != "+":
        return None
    sides = (expr.left, expr.right)
    ok = (ListComprehension, NameExpr, MemberExpr, OpExpr)
    if not all(isinstance(side, ok) for side in sides):
        return None
    if any(isinstance(side, OpExpr) and _list_sum_sides(side) is None for side in sides):
        return None
    return sides


def _shape_item_dim(ctx: FunctionContext | MethodContext, item: Expression, index: int) -> int | Type | None:
    """One dimension from an expression inside a list or starred/concatenated tuple shape."""
    value = _fold_int(item)
    if value is not None:
        return value
    if isinstance(item, (OpExpr, NameExpr)) or _is_extreme_call(item):
        try:
            folded = _builder_fold_dim_expr(ctx, item, index)
            if isinstance(folded, (int, TypeVarType)):
                return folded
        except Exception:
            _swallowed(ctx, "_shape_item_dim")
    lookup = getattr(ctx.api, "lookup_type_or_none", None)
    item_tp = lookup(item) if lookup is not None else None
    if item_tp is None:
        with ctx.api.msg.filter_errors():
            item_tp = expression_type(ctx.api, item)
    if item_tp is None:
        return None
    dim = _dim_value(item_tp)
    if dim is not None:
        return dim
    plain = get_proper_type(item_tp)
    if isinstance(plain, Instance) and plain.type.fullname == INT_FULLNAME:
        return plain.copy_modified(last_known_value=None)
    return None


def _shape_sequence_dims(
    ctx: FunctionContext | MethodContext, tp: Type | None, expr: Expression | None, depth: int = 0
) -> tuple[str, list[int | Type]] | None:
    """`(kind, dims)` of a list or tuple shape built with slices, stars or `+`, else None."""
    if depth > 6:
        return None
    if isinstance(expr, OpExpr) and expr.op == "+":
        left = _shape_sequence_dims(ctx, None, expr.left, depth + 1)
        right = _shape_sequence_dims(ctx, None, expr.right, depth + 1)
        if left is not None and right is not None and left[0] == right[0]:
            combined = left[1] + right[1]
            return (left[0], combined) if len(combined) <= MAX_RANK else None
        return None
    if isinstance(expr, ListExpr) or (
        isinstance(expr, TupleExpr) and (depth > 0 or any(isinstance(i, StarExpr) for i in expr.items))
    ):
        kind = "list" if isinstance(expr, ListExpr) else "tuple"
        out: list[int | Type] = []
        for item in expr.items:
            if isinstance(item, StarExpr):
                inner = _shape_sequence_dims(ctx, None, item.expr, depth + 1)
                if inner is None:
                    return None
                out.extend(inner[1])
            else:
                dim = _shape_item_dim(ctx, item, len(out))
                if dim is None:
                    return None
                out.append(dim)
            if len(out) > MAX_RANK:
                return None
        return kind, out
    listed = _list_of_shape(ctx, expr)
    if listed is not None:
        return "list", listed
    if tp is not None and isinstance(get_proper_type(tp), TupleType):
        proper = get_proper_type(tp)
        assert isinstance(proper, TupleType)
        sizes: list[int | Type] = []
        for item_tp in proper.items:
            if isinstance(item_tp, UnpackType):
                return None
            dim = _dim_value(item_tp)
            if dim is None:
                plain = get_proper_type(item_tp)
                if not (isinstance(plain, Instance) and plain.type.fullname == INT_FULLNAME):
                    return None
                dim = plain.copy_modified(last_known_value=None)
            sizes.append(dim)
        return "tuple", sizes
    if expr is not None:
        tuple_dims = _tuple_sizes(ctx, expr)
        if tuple_dims is not None:
            return "tuple", tuple_dims
    return None


def _builder_seq_shape(
    ctx: FunctionContext | MethodContext, tp: Type, expr: Expression | None
) -> list[int | Type] | None:
    """Dims of a list/concatenated/starred shape sequence when at least one axis is provable."""
    found = _shape_sequence_dims(ctx, tp, expr)
    if found is None or len(found[1]) > MAX_RANK:
        return None
    _, dims = found
    return dims if any(isinstance(d, (int, TypeVarType)) for d in dims) else None

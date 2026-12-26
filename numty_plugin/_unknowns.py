"""Fresh-unknown minting (Phase 3, #197). Leaf: _errors, _forms and mypy only.

Aliases STATE.unknown_* (Phase 4 Phase 0 verbatim bundle; _state owns
the singletons). _fresh_unknown via facade patch in tests still works:
facade callers (_dim_*) resolve _fresh_unknown through the facade
global; _unknowns must never be called directly from _fft etc.
"""
from __future__ import annotations

import ast
import hashlib
import os
import re
import sys
from functools import lru_cache
from typing import TYPE_CHECKING

from mypy.checker_state import checker_state
from mypy.erasetype import erase_typevars
from mypy.nodes import Decorator, FuncDef
from mypy.subtypes import is_same_type
from mypy.types import AnyType, CallableType, TypeOfAny, TypeVarId, TypeVarType

from ._errors import _swallowed
from ._forms import (
    _ONCE_MARK, _REPEATS_MARK, _is_own_size_fullname, _is_rewritten_fullname, _is_single_site_fullname,
    _is_unknown_fullname, _one_mask,
)
from ._state import STATE

if TYPE_CHECKING:
    from mypy.options import Options
    from mypy.plugin import (
        AttributeContext,
        FunctionContext,
        FunctionSigContext,
        MethodContext,
        MethodSigContext,
    )
    from mypy.types import Type

# The path mypy gives the program of `mypy -c`.
COMMAND_PATH = "<string>"

_unknown_ids = STATE.unknown_ids
# Display names of unknowns by fullname, and how many distinct unknowns
# each (module, line) has minted. Names only: identity stays the id.
_unknown_names = STATE.unknown_names
_unknown_per_line = STATE.unknown_per_line


def _id_of_key(ids: dict[str, TypeVarId], key: str) -> TypeVarId:
    """The id of the variable for `key`: the same in every process.

    mypy writes the id to its cache with the type, and compares sizes by
    it. A number from mypy's counter is another one in the next run, and
    can be the number of another size there. This one depends on the key
    only, and is far above every number the counter gives.
    """
    vid = ids.get(key)
    if vid is None:
        number = int.from_bytes(hashlib.blake2b(key.encode(), digest_size=7).digest(), "big")
        vid = ids[key] = TypeVarId(number | 1 << 56)
    return vid


def fallback_any(options: Options | None = None) -> AnyType:
    """The item type of the `tuple[Any, ...]` behind a shape or a tuple of arrays.

    mypy counts an Any in an argument when it picks an overload, and then
    answers `Any` where several fit. That keeps a call numty does not
    solve (`np.atleast_2d(u)` of a union) without a claim. The kind is
    not the one of an Any that the author wrote, which
    `--disallow-any-explicit` refuses. Under `--disallow-any-expr` each
    use of an array would be an error, so in a module with that flag it
    is the kind mypy does not count. `options` are the ones of the
    module, read from the type checker when it runs.
    """
    if options is None:
        options = getattr(checker_state.type_checker, "options", None)
    strict = options is not None and options.disallow_any_expr
    return AnyType(TypeOfAny.special_form if strict else TypeOfAny.implementation_artifact)


def _is_same_unknown(a: int | Type, b: int | Type) -> bool:
    """Same ?U on both sides (issue #63): one mask site serves every
    comprehension element, so equality would be a false proof."""
    return (
        isinstance(a, TypeVarType)
        and isinstance(b, TypeVarType)
        and a.fullname == b.fullname
        and _is_unknown_fullname(a.fullname)
    )


def _is_single_site(a: int | Type) -> bool:
    """A site unknown minted outside a loop, a comprehension or a lambda (issue 352).

    Its site ran once, so every use is one size: `q` and `r` of one
    `np.linalg.qr` share it. One minted where it repeats stays unproved.
    """
    return isinstance(a, TypeVarType) and _is_single_site_fullname(a.fullname)


def _is_one_size_unknown(a: int | Type) -> bool:
    """An unknown that is one size on every use: a site that ran once or an own size.

    Not one minted in a loop or a comprehension (issues #63, 328). The
    count of a mask that a loop writes is one size in each pass, and an
    operation on it (`X[keep].T @ X[keep]`) is read as one of one pass.
    """
    return _is_single_site(a) or (
        isinstance(a, TypeVarType) and (_is_own_size_fullname(a.fullname) or _is_rewritten_fullname(a.fullname))
    )


def _unknown_display_name(module: str, line: int, fullname: str) -> str:
    """Readable, per-site name for an unknown: ?U@14, then ?U@14b, ...

    Named after the line that minted it, so unrelated unknowns print
    differently and the name points at its source; a second distinct
    site on the same line gets a letter suffix. Stable per site, like
    the id, so re-checks and overload candidates print identically.
    """
    name = _unknown_names.get(fullname)
    if name is None:
        n = _unknown_per_line.get((module, line), 0)
        _unknown_per_line[(module, line)] = n + 1
        if n == 0:
            suffix = ""
        elif n < 26:
            suffix = chr(ord("a") + n)
        else:
            suffix = f"_{n + 1}"
        name = f"?U@{line}{suffix}"
        _unknown_names[fullname] = name
    return name


_MODULE_AST_CACHE: dict[str, tuple[float, ast.Module]] = {}


def _command_text() -> str:
    """The program of `mypy -c PROGRAM`: mypy gives a plugin no other way to it."""
    if "mypy" not in os.path.normpath(sys.argv[0]).removesuffix(".exe").split(os.sep)[-2:]:
        raise FileNotFoundError(COMMAND_PATH)
    given = []
    rest = iter(sys.argv[1:])
    for arg in rest:
        if arg in ("-c", "--command"):
            given.append(next(rest, ""))
        elif arg.startswith("--command="):
            given.append(arg.removeprefix("--command="))
        elif arg.startswith("-c"):
            given.append(arg[2:])
    if not given:
        raise FileNotFoundError(COMMAND_PATH)
    return "\n".join(given)


def source_path(path: str) -> str:
    """The file mypy reads for the module at `path`: another one under `--shadow-file`."""
    for checked, read in STATE.shadow_files:
        if path == checked or (os.path.exists(path) and os.path.exists(checked) and os.path.samefile(path, checked)):
            return read
    return path


def _module_ast(path: str) -> ast.Module | None:
    """The module at `path` as `ast` reads it, None where it cannot be read.

    It is parsed from its bytes, as Python and mypy do: a byte order mark
    and an encoding cookie count.
    """
    try:
        path = source_path(path)
        mtime = 0.0 if path == COMMAND_PATH else os.path.getmtime(path)
        hit = _MODULE_AST_CACHE.get(path)
        if hit is not None and hit[0] == mtime:
            return hit[1]
        if path == COMMAND_PATH:
            mod = ast.parse(_command_text())
        else:
            with open(path, "rb") as fh:
                mod = ast.parse(fh.read())
    except (OSError, SyntaxError, ValueError):
        return None
    _MODULE_AST_CACHE[path] = (mtime, mod)
    return mod


@lru_cache(maxsize=64)
def _parameters_in(mod: ast.Module) -> dict[str, list[list[str]]]:
    """By the name of a function in its module (`Model.fit`), the parameters of each definition of it, in order."""
    found: dict[str, list[list[str]]] = {}

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = child.args
                every = (*args.posonlyargs, *args.args, args.vararg, *args.kwonlyargs, args.kwarg)
                found.setdefault(prefix + child.name, []).append([arg.arg for arg in every if arg is not None])
            elif isinstance(child, ast.stmt):
                visit(child, f"{prefix}{child.name}." if isinstance(child, ast.ClassDef) else prefix)

    visit(mod, "")
    return found


def parameter_names(definition: object) -> list[str]:
    """The names of the parameters of a function, positional-only ones too, [] where they are not known.

    mypy's cache keeps no name of a positional-only parameter and no
    parameters in the definition, so in a warm run they are read from
    the source. Definitions of one name (overloads) are told apart by
    the names the cache has.
    """
    func = getattr(definition, "func", definition)
    arguments = getattr(func, "arguments", None)
    if arguments:
        return [argument.variable.name for argument in arguments]
    kept: list[str | None] = getattr(func, "arg_names", None) or []
    module, _, name = (getattr(func, "fullname", None) or "").rpartition(".")
    modules = getattr(checker_state.type_checker, "modules", None) or {}
    while module and module not in modules:
        module, _, owner = module.rpartition(".")
        name = f"{owner}.{name}"
    mod = _module_ast(modules[module].path) if module else None
    written = _parameters_in(mod).get(name, []) if mod is not None else []
    fits = [
        names
        for names in written
        if len(names) == len(kept) and all(had is None or had == now for had, now in zip(kept, names))
    ]
    return fits[0] if len(fits) == 1 else []


def has_own_parameters(sig: CallableType) -> bool:
    """Whether the parameters of `sig` are the ones its definition is written with, past a bound `self`.

    A decorator can take one away, add one or give them another order.
    Its result then has other names, kinds or types than the function.
    """
    definition = sig.definition
    # The definition is the function itself in a type from mypy's cache.
    func = definition.func if isinstance(definition, Decorator) else definition
    if not isinstance(func, FuncDef) or not func.is_decorated:
        return True
    written = func.type
    if not isinstance(written, CallableType):
        return False
    bound = 1 if func.info and len(written.arg_types) == len(sig.arg_types) + 1 else 0
    return (
        written.arg_names[bound:] == sig.arg_names
        and written.arg_kinds[bound:] == sig.arg_kinds
        and all(is_same_type(erase_typevars(a), erase_typevars(b))
                for a, b in zip(written.arg_types[bound:], sig.arg_types))
    )


# Code that runs any number of times per call of the function around it.
_AST_REPEATED = (
    ast.For, ast.AsyncFor, ast.While, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.Lambda,
)
# Per file: its tree, and by line the spans of the repeated code there.
_REPEATED_SPANS: dict[str, tuple[ast.Module, dict[int, list[tuple[int, int, int, int]]]]] = {}


def _in_repeated_code(
    ctx: FunctionContext | MethodContext | AttributeContext | FunctionSigContext | MethodSigContext,
) -> bool:
    """Whether the call is inside a loop, a comprehension or a lambda (issue 328).

    A site there can give a different size on each run. Any failure
    counts as inside: the answer only ever withholds a proof.
    """
    try:
        tree = getattr(ctx.api, "tree", None)
        path = getattr(tree, "path", None)
        mod = _module_ast(path) if isinstance(path, str) else None
        if mod is None or not isinstance(path, str):
            return True
        hit = _REPEATED_SPANS.get(path)
        if hit is None or hit[0] is not mod:
            spans: dict[int, list[tuple[int, int, int, int]]] = {}
            for node in ast.walk(mod):
                if isinstance(node, _AST_REPEATED):
                    end = node.end_lineno or node.lineno
                    for line in range(node.lineno, end + 1):
                        spans.setdefault(line, []).append(
                            (node.lineno, node.col_offset, end, node.end_col_offset or 1 << 30)
                        )
            hit = (mod, spans)
            _REPEATED_SPANS[path] = hit
        at = (ctx.context.line, ctx.context.column)
        return any((l0, c0) <= at < (l1, c1) for l0, c0, l1, c1 in hit[1].get(at[0], []))
    except Exception:
        _swallowed(ctx, "_in_repeated_code")
        return True


def _fresh_unknown(
    ctx: FunctionContext | MethodContext | AttributeContext | FunctionSigContext | MethodSigContext,
    role: str,
    index: int,
) -> TypeVarType:
    """A fresh unknown dim, stable per source site across passes.

    Data-dependent sizes (mask counts, dynamic lengths, uninferable
    reshapes) cannot be spelled, but their positions are known: mint a
    variable for the position instead of failing or bailing. Site-keyed
    (target + line + column + role + index) so overload candidates and
    re-checks mint the identical variable — differing ids would look
    like disagreement to overload resolution and collapse to Any.
    Unknowns unify with anything, so they dissolve precision but can
    never produce a false error; ranks and known dims keep checking
    around them.
    """
    tree = getattr(ctx.api, "tree", None)
    module = getattr(tree, "fullname", "") or ""
    line = ctx.context.line
    column = ctx.context.column
    mark = "" if _in_repeated_code(ctx) else _ONCE_MARK
    key = f"{module}_{line}_{column}_{role}_{index}{mark}"
    vid = _id_of_key(_unknown_ids, key)
    fullname = f"__numty_unknown__.{key}"
    upper = ctx.api.named_generic_type("builtins.int", [])
    return TypeVarType(
        name=_unknown_display_name(module, line, fullname),
        fullname=fullname,
        id=vid,
        values=[],
        upper_bound=upper,
        default=AnyType(TypeOfAny.from_omitted_generics),
        line=line,
        column=column,
    )


def _fresh_mask_count(
    ctx: FunctionContext | MethodContext | AttributeContext | FunctionSigContext | MethodSigContext,
    var_key: str,
    repeats: bool = False,
) -> TypeVarType:
    """One unknown per mask variable (issue #288), stable across passes.

    `var_key` is `module::func::varname` for a mask variable that is not
    rebound between uses (best-effort flow-insensitive check at the call
    site; any reassignment in the same function bails to a fresh
    per-site unknown). The same variable reuses the same id, so
    `ids[keep]` and `d[0, keep]` share `?U`; different variables mint
    different ids. The fullname carries `.maskcount_` so the
    report can tell a selection count from a generic unknown, while the
    default checks treat it like any unknown (silent, unifying), except
    that one count against itself plus a constant is a shape error, as
    `N-1` against `N` is (issue 328). `repeats` says the variable is
    bound in a loop or a comprehension, where it holds a mask per run:
    then nothing is proved from the count.

    The key ends with the writes into the mask before the use
    (`_bindings._count_writes`). The counts of one mask have one id,
    whatever was written: mypy compares sizes by the id, and
    `sel = x[keep]` in a loop that writes into `keep` is right. The
    plugin compares them by their full names, which differ.
    """
    tree = getattr(ctx.api, "tree", None)
    module = getattr(tree, "fullname", "") or ""
    line = ctx.context.line
    column = ctx.context.column
    mark = _REPEATS_MARK if repeats else ""
    key = _one_mask(f"{module}.maskcount_{var_key}{mark}")
    vid = _id_of_key(_unknown_ids, key)
    fullname = f"__numty_unknown__.maskcount_{var_key}{mark}"
    upper = ctx.api.named_generic_type("builtins.int", [])
    return TypeVarType(
        name=_unknown_display_name(module, line, fullname),
        fullname=fullname,
        id=vid,
        values=[],
        upper_bound=upper,
        default=AnyType(TypeOfAny.from_omitted_generics),
        line=line,
        column=column,
    )


_OWN_SIZE_MARK = ".ownsize_"
# In the name key of an unknown that an attribute holds (`self.sel = x[x > 0]`).
_HELD_MARK = "heldunknown_"


def _held_origin(a: int | Type) -> str | None:
    """The attribute and the site of an unknown read from an attribute, without the object it is of, else None."""
    found = re.search(rf"{_HELD_MARK}([^'\",\s()]+)", a.fullname) if isinstance(a, TypeVarType) else None
    return found[1] if found else None


_own_size_per_line: dict[tuple[str, int, str], int] = {}


def _fresh_own_size(
    ctx: FunctionContext | MethodContext | AttributeContext | FunctionSigContext | MethodSigContext,
    name: str,
    name_key: str,
    holder: tuple[str, str] | None = None,
) -> TypeVarType:
    """The size a call's result has for a name only the callee's return declares (issue 307).

    With `holder` (a variable's name and a key for it), the size is the
    one a property of the object in that variable names: every read
    through the variable gives the same unknown, printed `?var.K`.

    `def bounds(seg: I64[N]) -> tuple[I64[K], I64[K]]`: no argument
    binds `K`, so the function chooses it. One call gives one unknown
    for every position declared `K` (keyed by the call site and the
    name), and another name of the same return gives another. It prints
    as `?K@line`. The fullname carries `.ownsize_`: like a selection
    count, it is a size of its own for the names report, and an unknown
    for every default check, except that one such size against itself
    plus a constant is a shape error, as `N-1` against `N` is (issue
    328). A call, or a read, in a loop or a comprehension can choose a
    size per run, so nothing is proved from what it gives.
    """
    tree = getattr(ctx.api, "tree", None)
    module = getattr(tree, "fullname", "") or ""
    line = ctx.context.line
    column = ctx.context.column
    # Through a variable the object in it decides, not the read: its
    # key says whether the variable is bound in a loop or comprehension.
    repeats = _in_repeated_code(ctx) if holder is None else holder[1].endswith("::loop")
    mark = _REPEATS_MARK if repeats else ""
    if holder is None:
        key = f"{module}_ownsize_{line}_{column}_{name_key}{mark}"
    else:
        key = f"{module}_ownsize_{holder[1]}_{name_key}{mark}"
    vid = _id_of_key(_unknown_ids, key)
    fullname = f"__numty_unknown__{_OWN_SIZE_MARK}{key}"
    display = _unknown_names.get(fullname)
    if display is None:
        if holder is None:
            n = _own_size_per_line.get((module, line, name), 0)
            _own_size_per_line[(module, line, name)] = n + 1
            suffix = "" if n == 0 else (chr(ord("a") + n) if n < 26 else f"_{n + 1}")
            display = f"?{name}@{line}{suffix}"
        else:
            display = f"?{holder[0]}.{name}"
        _unknown_names[fullname] = display
    upper = ctx.api.named_generic_type("builtins.int", [])
    return TypeVarType(
        name=display,
        fullname=fullname,
        id=vid,
        values=[],
        upper_bound=upper,
        default=AnyType(TypeOfAny.from_omitted_generics),
        line=line,
        column=column,
    )


def _fresh_int_symbol(
    ctx: FunctionContext | MethodContext | AttributeContext | FunctionSigContext | MethodSigContext,
    name: str,
    var_key: str,
) -> TypeVarType:
    """The value of an `int` variable bound once, as an unknown named `?name`.

    `window[k - 1 :]` on an axis of size `N` is `N-?k+1`. It is an
    unknown like any other: nothing is proved from it, and a formula
    over it is only compared under the numty-names code.
    """
    tree = getattr(ctx.api, "tree", None)
    module = getattr(tree, "fullname", "") or ""
    key = f"{module}_intvar_{var_key}"
    vid = _id_of_key(_unknown_ids, key)
    fullname = f"__numty_unknown__.intvar_{var_key}"
    _unknown_names.setdefault(fullname, f"?{name}")
    upper = ctx.api.named_generic_type("builtins.int", [])
    return TypeVarType(
        name=_unknown_names[fullname],
        fullname=fullname,
        id=vid,
        values=[],
        upper_bound=upper,
        default=AnyType(TypeOfAny.from_omitted_generics),
        line=ctx.context.line,
        column=ctx.context.column,
    )

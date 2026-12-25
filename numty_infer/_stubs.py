"""Generate ``.pyi`` stub files for inferred shape signatures (``--stubs``).

A stub has the inferred functions and methods, with the ``numty`` and
``TypeVar`` imports that they need, so callers can adopt static shape
checking with zero edits to ``.py`` files. mypy reads the stub in place of
the module, so every other name of the module is there too, as ``Any``.
"""
from __future__ import annotations

import ast
from collections.abc import Container, Iterator

from ._bindings import bindings, bound_names, is_generator, keeps_calls, module_functions
from ._emit import is_typevar, qualified_libraries
from ._ir import LIBRARY_IMPORT_MODULE, PRELUDE_DIMS, InferredFunction

_Function = ast.FunctionDef | ast.AsyncFunctionDef
# Decorators that a stub writes, and one that does not change what a call gives.
_WRITTEN_DECORATORS = frozenset({"staticmethod", "classmethod", "property"})
_IGNORED_DECORATORS = frozenset({"abstractmethod"})
# Bases that do not stand beside another base, or give the members of the class a meaning of their own.
_SPECIAL_BASES = frozenset({
    "object", "Any", "Protocol", "NamedTuple", "TypedDict", "Generic",
    "Enum", "IntEnum", "StrEnum", "Flag", "IntFlag", "ReprEnum",
})
_ANY_ATTRIBUTE = """\
    def __getattr__(self, name: str) -> Any: ...
    def __setattr__(self, name: str, value: Any) -> None: ..."""
_ANY_NAME = "def __getattr__(name: str) -> Any: ..."


def _format_arg(
    arg: ast.arg,
    *,
    inferred: InferredFunction,
    heads: str,
    has_default: bool,
) -> str:
    spec = inferred.params.get(arg.arg)
    if spec is not None:
        ann = heads + spec.format()
    elif arg.annotation is not None:
        ann = ast.unparse(arg.annotation)
    else:
        ann = None
    out = f"{arg.arg}: {ann}" if ann is not None else arg.arg
    if has_default:
        out += " = ..."
    return out


def _format_def_stub(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    inferred: InferredFunction,
    *,
    heads: str = "",
    indent: str = "",
) -> str:
    args = fn.args
    pos_all = list(args.posonlyargs) + list(args.args)
    n_pos_defaults = len(args.defaults)
    first_default_idx = len(pos_all) - n_pos_defaults

    parts: list[str] = []
    for i, a in enumerate(args.posonlyargs):
        parts.append(_format_arg(a, inferred=inferred, heads=heads, has_default=i >= first_default_idx))
    if args.posonlyargs:
        parts.append("/")
    offset = len(args.posonlyargs)
    for j, a in enumerate(args.args):
        parts.append(_format_arg(a, inferred=inferred, heads=heads, has_default=(offset + j) >= first_default_idx))
    if args.vararg is not None:
        va = args.vararg
        parts.append(f"*{va.arg}: {ast.unparse(va.annotation)}" if va.annotation is not None else f"*{va.arg}")
    elif args.kwonlyargs:
        parts.append("*")
    for a, default in zip(args.kwonlyargs, args.kw_defaults):
        parts.append(_format_arg(a, inferred=inferred, heads=heads, has_default=default is not None))
    if args.kwarg is not None:
        ka = args.kwarg
        parts.append(f"**{ka.arg}: {ast.unparse(ka.annotation)}" if ka.annotation is not None else f"**{ka.arg}")

    ret = ""
    if inferred.returns is not None:
        ret = f" -> {heads}{inferred.returns.format()}"
    elif fn.returns is not None:
        ret = f" -> {ast.unparse(fn.returns)}"
    else:
        ret = " -> Any"

    # An async generator is called as a plain function.
    prefix = "async def" if isinstance(fn, ast.AsyncFunctionDef) and not is_generator(fn) else "def"
    return f"{indent}{prefix} {fn.name}({', '.join(parts)}){ret}: ..."


def _names_in(text: str) -> set[str]:
    """The names of an annotation written as a string: ``"Namespace | None"``."""
    try:
        return {node.id for node in ast.walk(ast.parse(text, mode="eval")) if isinstance(node, ast.Name)}
    except SyntaxError:
        return set()


def _top_level(tree: ast.Module) -> Iterator[ast.stmt]:
    """The module's statements, with those of an ``if TYPE_CHECKING:``."""
    for stmt in tree.body:
        if isinstance(stmt, ast.If) and ast.unparse(stmt.test).rpartition(".")[2] == "TYPE_CHECKING":
            yield from stmt.body
        else:
            yield stmt


def _names_of_annotations(functions: list[_Function]) -> set[str]:
    """The names in the annotations kept from the source: `Namespace` of `xp: Namespace`."""
    used: set[str] = set()
    for fn in functions:
        args = [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs, fn.args.vararg, fn.args.kwarg]
        for ann in [fn.returns, *(arg.annotation for arg in args if arg is not None)]:
            nodes = list(ast.walk(ann)) if ann is not None else []
            for node in nodes:
                if isinstance(node, ast.Name):
                    used.add(node.id)
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    used.update(_names_in(node.value))
    return used


def _imports_of(tree: ast.Module, used: set[str]) -> tuple[list[str], set[str]]:
    """The file's imports that bind the names in ``used``, and the names they bind."""
    lines: list[str] = []
    bound: set[str] = set()
    for stmt in _top_level(tree):
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            names = [a for a in stmt.names if (a.asname or a.name).partition(".")[0] in used]
            if names:
                bound |= {(a.asname or a.name).partition(".")[0] for a in names}
                if isinstance(stmt, ast.Import):
                    lines.append(ast.unparse(ast.Import(names)))
                else:
                    lines.append(ast.unparse(ast.ImportFrom(stmt.module, names, stmt.level)))
    return lines, bound


def _reexports(tree: ast.Module, own_modules: Container[str | None], taken: set[str]) -> tuple[list[str], set[str]]:
    """What the file imports from the modules beside it, for callers that take it from here: `from pkg import f`."""
    lines: list[str] = []
    bound: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.ImportFrom) and (stmt.level > 0 or stmt.module in own_modules):
            names = [ast.alias(a.name, a.asname or a.name) for a in stmt.names if (a.asname or a.name) not in taken]
            if [a.name for a in names] == ["*"]:
                names = [ast.alias("*")]
            if names:
                bound |= {a.asname or a.name for a in names}
                lines.append(ast.unparse(ast.ImportFrom(stmt.module, names, stmt.level)))
    return lines, bound


def _binds_unseen_names(tree: ast.Module, own_modules: Container[str | None]) -> bool:
    """Whether the module can have names that no statement shows: `from x import *`, `globals()["f"] = f`."""
    return any(
        isinstance(stmt, ast.ImportFrom) and stmt.names[0].name == "*"
        and stmt.level == 0 and stmt.module not in own_modules
        for stmt in tree.body
    ) or any(
        (isinstance(sub, ast.Name) and sub.id in ("globals", "exec"))
        or (isinstance(sub, ast.FunctionDef) and sub.name == "__getattr__")
        for sub in ast.walk(tree)
    )


def _kept_bases(cls: ast.ClassDef, importable: set[str], classes: set[str]) -> list[str]:
    """The bases that the stub can name. `Any` stands for the others."""
    kept: list[str] = []
    for base in cls.bases:
        root = base
        while isinstance(root, ast.Attribute):
            root = root.value
        last = base.attr if isinstance(base, ast.Attribute) else getattr(base, "id", None)
        if last in _SPECIAL_BASES or not isinstance(base, (ast.Name, ast.Attribute)):
            return []
        if isinstance(root, ast.Name) and root.id in importable | classes:
            kept.append(ast.unparse(base))
    return kept


def render_stub(
    src: str,
    inferred_list: list[InferredFunction],
    *,
    own_modules: Container[str | None] = (),
    always: bool = False,
) -> str:
    """Render a ``.pyi`` stub for the module ``src``, with the inferred functions and methods.

    ``own_modules`` are the modules of the same repository, by their full
    names: what the module imports from them can be imported from its stub.
    Returns ``""`` when no function in ``inferred_list`` has inferred
    edits, unless ``always``: mypy finds the stubs in a package only when
    the package itself has one.
    """
    by_line = {fn.lineno: fn for fn in inferred_list if fn.has_edits}
    if not by_line and not always:
        return ""

    tree = ast.parse(src)
    primary, qualified = qualified_libraries(by_line.values(), tree) if by_line else ("numpy", {})
    needed_by_module: dict[str, set[str]] = {}
    needed_tvars: set[str] = set()
    emitted: list[_Function] = []
    blocks: list[str] = []
    here: set[str] = set()  # the names that the stub defines

    def signature(fn: _Function, inf: InferredFunction, indent: str = "") -> str:
        for spec in [*inf.params.values(), *([inf.returns] if inf.returns is not None else [])]:
            if inf.library not in qualified:
                needed_by_module.setdefault(inf.import_module, set()).add(spec.head)
            bare = spec.one_d_bare_name()
            if bare is not None:
                if bare in PRELUDE_DIMS:
                    needed_by_module.setdefault(LIBRARY_IMPORT_MODULE[primary], set()).add(bare)
                else:
                    needed_tvars.add(bare)
        emitted.append(fn)
        heads = f"{qualified[inf.library]}." if inf.library in qualified else ""
        return _format_def_stub(fn, inf, heads=heads, indent=indent)

    # A call of a name runs the last function of that name, and not under `@jax.vmap`.
    for name, fn in module_functions(tree).items():
        if fn.lineno in by_line:
            blocks.append(signature(fn, by_line[fn.lineno]))
            here.add(name)

    classes = {stmt.name: stmt for stmt in tree.body if isinstance(stmt, ast.ClassDef)}
    todo = [cls for cls in classes.values() if any(getattr(member, "lineno", 0) in by_line for member in cls.body)]
    written: dict[str, ast.ClassDef] = {}
    while todo:
        cls = todo.pop()
        written[cls.name] = cls
        todo += [classes[b.id] for b in cls.bases if isinstance(b, ast.Name) and b.id in classes.keys() - written]
    imports = [stmt for stmt in _top_level(tree) if isinstance(stmt, (ast.Import, ast.ImportFrom))]
    imported = {name for stmt in imports for name in bound_names(stmt)} - {"*"}
    subclasses_any = False
    base_names: set[str] = set()
    for cls in sorted(written.values(), key=lambda cls: cls.lineno):
        bases = _kept_bases(cls, imported, set(written))
        base_names |= {base.partition(".")[0] for base in bases}
        lines: list[str] = []
        complete = not cls.bases and not cls.keywords and not _sets_attributes(cls)
        members = [pair for part in cls.body for pair in bindings(part)]
        names = [name for name, _ in members]
        if cls.decorator_list or "__new__" in names:  # `@dataclass` writes an `__init__`
            names.append("__init__")
        for name in dict.fromkeys(names):
            member = next((part for other, part in members if other == name), cls)
            inf = by_line.get(getattr(member, "lineno", 0))
            decorators = _written_decorators(member) if names.count(name) == 1 else None
            if isinstance(member, _Function) and inf is not None and decorators is not None:
                lines += [f"    @{decorator}" for decorator in decorators]
                lines.append(signature(member, inf, indent="    "))
                continue
            complete = False
            if name == "__init__":
                lines.append("    def __init__(self, *args: Any, **kwargs: Any) -> None: ...")
            elif name not in ("__getattr__", "__setattr__", "__new__", "__slots__", "__doc__", "__match_args__"):
                lines.append(f"    {name}: Any")
        if complete and lines:
            lines.insert(0, f"class {cls.name}:")
        else:
            lines = [f"class {cls.name}({', '.join([*bases, 'Any'])}):", *lines, _ANY_ATTRIBUTE]
            subclasses_any = True
        blocks.append("\n".join(lines))
        here.add(cls.name)

    used = _names_of_annotations(emitted)
    sources = {id(stmt): name for stmt in tree.body if is_typevar(stmt) for name in bound_names(stmt)}
    header: list[str] = []
    for mod_name in sorted(needed_by_module):
        header.append(f"from {mod_name} import {', '.join(sorted(needed_by_module[mod_name]))}")
        here |= needed_by_module[mod_name]
    header.extend(f"import {LIBRARY_IMPORT_MODULE[lib]} as {alias}" for lib, alias in qualified.items())
    again, names_again = _reexports(tree, own_modules, here)
    header += again
    here |= names_again
    kept, names_kept = _imports_of(tree, (used | base_names) - here)
    header += [line for line in kept if line not in header]
    here |= names_kept
    tvars = [f'{tv} = TypeVar("{tv}", bound=int)' for tv in sorted(needed_tvars)]
    here |= needed_tvars
    for stmt in tree.body:
        if sources.get(id(stmt), "") in used - here:
            tvars.append(ast.unparse(stmt))
            here.add(sources[id(stmt)])
    others = {
        name for stmt in tree.body for name in bound_names(stmt)
        if not (isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__")
    }
    others |= {name for sub in ast.walk(tree) if isinstance(sub, ast.Global) for name in sub.names}
    values = [f"{name}: Any" for name in sorted(others - here - {"*", "Any", "TypeVar", "__getattr__"})]
    if _binds_unseen_names(tree, own_modules):
        blocks.append(_ANY_NAME)

    body = "\n\n".join((["\n".join(values)] if values else []) + blocks)
    text = "\n".join([*header, *tvars])
    typing_names = [
        name for name, wanted in (("Any", "Any" in _words(f"{text}\n{body}")), ("TypeVar", bool(tvars))) if wanted
    ]
    if typing_names:
        header.insert(0, f"from typing import {', '.join(typing_names)}")
    if subclasses_any:
        header.insert(0, "# mypy: allow-subclassing-any")  # `--strict` refuses it
    return "\n\n".join(part for part in ("\n".join([*header, *tvars]), body) if part) + "\n"


def _sets_attributes(cls: ast.ClassDef) -> bool:
    """Whether the class can have attributes that its body does not show: `self.w = w`."""
    return any(
        (isinstance(sub, ast.Attribute) and isinstance(sub.ctx, ast.Store))
        or (isinstance(sub, ast.Name) and sub.id == "setattr")
        for sub in ast.walk(cls)
    )


def _written_decorators(fn: ast.AST) -> list[str] | None:
    """The decorators of a method for the stub, None when one of them can give a call another shape."""
    if not isinstance(fn, _Function):
        return None
    names = [getattr(dec, "id", None) or getattr(dec, "attr", None) for dec in fn.decorator_list]
    known = _WRITTEN_DECORATORS | _IGNORED_DECORATORS
    others = [dec for dec, name in zip(fn.decorator_list, names) if name not in known]
    plain = ast.FunctionDef(fn.name, fn.args, fn.body, others)
    return [name for name in names if name in _WRITTEN_DECORATORS] if keeps_calls(plain) else None


def _words(text: str) -> set[str]:
    return {node.id for node in ast.walk(ast.parse(text)) if isinstance(node, ast.Name)}

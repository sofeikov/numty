"""Generate ``.pyi`` stub files for inferred shape signatures (``--stubs``).

A stub has the inferred functions and methods, so callers can adopt static
shape checking with zero edits to ``.py`` files. mypy reads the stub in place
of the module. ``def __getattr__(name: str) -> Any`` gives the callers every
name that the stub does not state. ``from module import *`` does not ask
``__getattr__``, so the public names are also listed, as ``Any``.
"""
from __future__ import annotations

import ast
import builtins
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from ._bindings import bindings, bound_names, is_generator, keeps_calls, module_functions
from ._emit import qualified_libraries
from ._ir import LIBRARY_IMPORT_MODULE, PRELUDE_DIMS, InferredFunction
from ._limits import MAX_REEXPORTS

_Function = ast.FunctionDef | ast.AsyncFunctionDef
# Decorators of a method that a stub writes, and one that does not change what a call gives.
_WRITTEN_DECORATORS = frozenset({"staticmethod", "classmethod", "property"})
_IGNORED_DECORATORS = frozenset({"abstractmethod"})
# Decorators that return an object with attributes of its own: `cached.cache_clear()`, `f.defvjp(...)`.
_ADDS_ATTRIBUTES = frozenset({
    "jit", "njit", "filter_jit", "script", "cache", "lru_cache", "custom_jvp", "custom_vjp",
})
# Decorators that leave a class what it is.
_CLASS_DECORATORS = frozenset({
    "dataclass", "define", "frozen", "mutable", "attrs", "s", "final", "total_ordering", "deprecated",
    "register_pytree_node_class", "register_pytree_with_keys_class", "register_dataclass", "jaxtyped", "beartype",
})
_REFLECTED = frozenset(
    f"__r{name}__" for name in (
        "add", "sub", "mul", "matmul", "truediv", "floordiv", "mod", "divmod", "pow", "lshift", "rshift",
        "and", "xor", "or",
    )
)
# Methods that mypy does not take from an attribute of type `Any`.
_CALLED_BY_NAME = frozenset({"__get__", "__set__", "__delete__", "__init_subclass__"})
_ENUM_DECORATORS = frozenset({"unique", "verify", "final"})
_TYPING = frozenset({"typing", "typing_extensions"})
# Bases that give a class members or a meaning that a partial stub cannot state.
_SPECIAL_BASES = frozenset({"Any", "Protocol", "Generic", "NamedTuple", "TypedDict", "type"})
_TYPE_PARAMETERS = frozenset({"TypeVar", "ParamSpec", "TypeVarTuple"})
# An override can have other sizes than the method it overrides, and a module can import what
# mypy does not find. A user of the stub can change neither.
_HEADER = "# mypy: ignore-errors"
_ANY_ATTRIBUTE = """\
    def __getattr__(self, name: str) -> Any: ...
    def __setattr__(self, name: str, value: Any) -> None: ..."""
_ANY_INIT = "    def __init__(self, *args: Any, **kwargs: Any) -> None: ..."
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

    if fn.name in ("__init__", "__init_subclass__"):
        ret = " -> None"  # mypy takes no other type here
    elif inferred.returns is not None:
        ret = f" -> {heads}{inferred.returns.format()}"
    elif fn.returns is not None:
        ret = f" -> {ast.unparse(fn.returns)}"
    else:
        ret = " -> Any"

    # An async generator is called as a plain function.
    prefix = "async def" if isinstance(fn, ast.AsyncFunctionDef) and not is_generator(fn) else "def"
    return f"{indent}{prefix} {fn.name}({', '.join(parts)}){ret}: ..."


def _names_in(node: ast.AST | None) -> set[str]:
    """The names in an annotation or a base, also in a part written as a string: ``"Namespace | None"``."""
    used: set[str] = set()
    for sub in ast.walk(node) if node is not None else ():
        if isinstance(sub, ast.Name):
            used.add(sub.id)
        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            try:
                used |= _names_in(ast.parse(sub.value, mode="eval"))
            except SyntaxError:
                pass
    return used


def _names_of_signature(fn: _Function) -> set[str]:
    args = [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs, fn.args.vararg, fn.args.kwarg]
    return _names_in(fn.returns).union(*(_names_in(arg.annotation) for arg in args if arg is not None))


def _last_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Call):
        return _last_name(node.args[0]) if _last_name(node.func) == "partial" and node.args else _last_name(node.func)
    return node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else None


@dataclass
class SourceModule:
    """One source file, with the name it is imported under, and what the names in it are bound to."""

    tree: ast.Module
    name: str = ""
    is_package: bool = False
    # The other files of the repository, by module name.
    others: Mapping[str, SourceModule] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.bound: dict[str, list[ast.AST]] = {}
        for stmt in self.tree.body:
            for name, part in bindings(stmt):
                if not (isinstance(part, ast.ImportFrom) and part.module == "__future__"):
                    self.bound.setdefault(name, []).append(part)
        self.stars = [part for part in self.bound.pop("*", []) if isinstance(part, ast.ImportFrom)]
        for sub in ast.walk(self.tree):
            if isinstance(sub, ast.Global):
                for name in sub.names:
                    self.bound.setdefault(name, []).append(sub)
        # A name that ends as deleted is not there for a caller.
        for name in [name for name, parts in self.bound.items() if _is_deleted(parts[-1])]:
            del self.bound[name]
        self.classes = {
            stmt.name: stmt for stmt in self.tree.body
            if isinstance(stmt, ast.ClassDef) and len(self.bound.get(stmt.name, ())) == 1
        }
        self._kinds: dict[str, str | None] = {}
        self._exported: set[str] | None = None

    def source_of(self, stmt: ast.ImportFrom) -> str:
        """The module that ``stmt`` imports from, by its full name."""
        if not stmt.level:
            return stmt.module or ""
        package = self.name.split(".") if self.is_package else self.name.split(".")[:-1]
        package = package[: len(package) - stmt.level + 1]
        return ".".join([*package, *([stmt.module] if stmt.module else [])])

    def imported(self, name: str) -> tuple[str, str] | None:
        """The module and the name in it that ``name`` is imported from, None when it is not an import.

        The first binding decides, as it does for mypy: ``try: import tomllib``.
        """
        part = self.bound.get(name, [None])[0]
        if isinstance(part, ast.ImportFrom):
            return self.source_of(part), next(a.name for a in part.names if (a.asname or a.name) == name)
        if isinstance(part, ast.Import):
            alias = next(a for a in part.names if (a.asname or a.name.partition(".")[0]) == name)
            return (alias.name if alias.asname else name), ""
        return None

    def dotted(self, node: ast.expr) -> str | None:
        """What ``node`` names, by the module it comes from: ``enum.Enum`` for ``Enum`` and for ``enum.Enum``."""
        if isinstance(node, ast.Attribute):
            root = self.dotted(node.value)
            return f"{root}.{node.attr}" if root is not None else None
        found = self.imported(node.id) if isinstance(node, ast.Name) else None
        return ".".join(filter(None, found)) if found is not None else None

    def _origin(self, node: ast.expr) -> tuple[SourceModule | None, str, str]:
        """The module of the repository that defines what ``node`` names, that module's name, and the name in it."""
        if isinstance(node, ast.Name) and node.id in self.classes:
            return self, self.name, node.id
        path = self.dotted(node) or ""
        for _ in range(MAX_REEXPORTS):  # `from pkg import Base`, which has it from `pkg.base`
            module, _, name = path.rpartition(".")
            source = self.others.get(module)
            if source is None or name in source.classes:
                return source, module, name
            stars = [source.source_of(star) for star in source.stars]
            given = next((star for star in stars if star in self.others and name in self.others[star].exported()), None)
            path = source.dotted(ast.Name(name)) or (f"{given}.{name}" if given is not None else "")
        return None, "", ""

    def kind(self, name: str) -> str | None:
        """How a stub can write the class: ``"class"``, ``"enum"`` or ``"fields"``. None when it cannot."""
        if name not in self._kinds:
            self._kinds[name] = None  # for a class among its own bases
            self._kinds[name] = self._kind_of(self.classes[name]) if name in self.classes else None
        return self._kinds[name]

    def _kind_of(self, cls: ast.ClassDef) -> str | None:
        kinds = [self._kind_of_base(base) for base in cls.bases]
        if getattr(cls, "type_params", None):
            return None
        decorators = {_last_name(decorator) for decorator in cls.decorator_list}
        if "enum" in kinds:
            plain = not cls.keywords and decorators <= _ENUM_DECORATORS and set(kinds) <= {"enum", "builtin", "class"}
            return "enum" if plain else None
        if "fields" in kinds:
            fields = all(
                isinstance(part, (ast.AnnAssign, ast.Pass))
                or (isinstance(part, ast.Expr) and isinstance(part.value, ast.Constant))
                for part in cls.body
            )
            return "fields" if fields and not decorators and set(kinds) == {"fields"} else None
        metaclass = all(kw.arg == "metaclass" and _last_name(kw.value) == "ABCMeta" for kw in cls.keywords)
        if not metaclass or None in kinds or not decorators <= _CLASS_DECORATORS:
            return None
        return None if decorators and self._has_reflected_operator(cls) else "class"

    def _has_reflected_operator(self, cls: ast.ClassDef) -> bool:
        """Whether ``2.0 * x`` can run a method of ``cls``. With a base ``Any`` mypy gives it to ``float``."""
        origins = [self._origin(base) for base in cls.bases]
        return any(name in _REFLECTED for part in cls.body for name in bound_names(part)) or any(
            source is not None and name in source.classes and source._has_reflected_operator(source.classes[name])
            for source, _, name in origins
        )

    def _kind_of_base(self, base: ast.expr) -> str | None:
        if isinstance(base, ast.Name) and base.id not in self.bound:
            known = not self.stars and base.id not in _SPECIAL_BASES and hasattr(builtins, base.id)
            return "builtin" if known else None
        source, module, name = self._origin(base)
        if source is not None or not name:
            return source.kind(name) if source is not None else None
        if module == "enum":
            return "enum" if name in ("Enum", "IntEnum", "StrEnum", "Flag", "IntFlag") else None
        if name in ("TypedDict", "NamedTuple") and module in _TYPING:
            return "fields"
        return None if name in _SPECIAL_BASES or name.endswith(("Enum", "Flag")) else "class"

    def exported(self) -> set[str]:
        """The names that ``from module import *`` binds, without those of a star import from another repository."""
        if self._exported is not None:
            return self._exported
        listed = self._listed()
        found: set[str] = set() if listed is None else set(listed)
        seen = {self.name}
        waiting: list[SourceModule] = [self] if listed is None else []
        while waiting:  # each module once: two can import each other
            module = waiting.pop()
            listed = None if module is self else module._listed()
            found |= {name for name in (module.bound if listed is None else listed) if not name.startswith("_")}
            sources = {module.source_of(star) for star in module.stars} if listed is None else set()
            waiting += [self.others[source] for source in sources - seen if source in self.others]
            seen |= sources
        self._exported = found
        return found

    def names_of_stars(self) -> dict[int, set[str]]:
        """What each star import from the repository binds, by its line."""
        sources = {star.lineno: self.others.get(self.source_of(star)) for star in self.stars}
        return {line: source.exported() for line, source in sources.items() if source is not None}

    def unseen_star(self) -> ast.ImportFrom | None:
        """A star import whose names are not known here, and are exported too."""
        unseen = [star for star in self.stars if self.source_of(star) not in self.others]
        return unseen[-1] if unseen and self._listed() is None else None

    def _listed(self) -> set[str] | None:
        """What ``__all__`` lists, None without it or when a part of it is not written out."""
        if "__all__" not in self.bound:
            return None
        names: set[str] = set()
        read = 0
        for stmt in self.tree.body:
            value: ast.expr | None = None
            if isinstance(stmt, (ast.Assign, ast.AugAssign, ast.AnnAssign)) and "__all__" in bound_names(stmt):
                value = stmt.value
                read += 1
            elif isinstance(stmt, ast.Expr) and ast.unparse(stmt).startswith("__all__."):
                call = stmt.value
                value = call.args[0] if isinstance(call, ast.Call) and call.args else None
                if ast.unparse(stmt).startswith("__all__.append("):
                    value = ast.List([value]) if value is not None else None
            else:
                continue
            if not isinstance(value, (ast.List, ast.Tuple)):
                return None
            for item in value.elts:
                if not (isinstance(item, ast.Constant) and isinstance(item.value, str)):
                    return None
                names.add(item.value)
        return names if read == len(self.bound["__all__"]) else None


def _is_deleted(part: ast.AST) -> bool:
    return isinstance(part, ast.Name) and isinstance(part.ctx, ast.Del)


class _Stub:
    """The parts of one stub, and the names that they need."""

    def __init__(self, module: SourceModule, inferred: Iterable[InferredFunction]) -> None:
        self.module = module
        self.by_line = {fn.lineno: fn for fn in inferred if fn.has_edits}
        self.primary, self.qualified = (
            qualified_libraries(self.by_line.values(), module.tree) if self.by_line else ("numpy", {})
        )
        self.needed: dict[str, set[str]] = {}  # numty module -> heads and ready-made dims
        self.dims: set[str] = set()  # the sizes that need a `TypeVar`
        self.used: set[str] = set()  # the names of the module that the stub reads
        self.here: set[str] = set()  # the names that the stub defines
        self.shaped = 0

    def signature(self, fn: _Function, indent: str = "") -> str:
        inf = self.by_line[fn.lineno]
        for spec in [*inf.params.values(), *([inf.returns] if inf.returns is not None else [])]:
            if inf.library not in self.qualified:
                self.needed.setdefault(inf.import_module, set()).add(spec.head)
            bare = spec.one_d_bare_name()
            if bare is not None:
                if bare in PRELUDE_DIMS and not self._is_type_parameter(bare):
                    self.needed.setdefault(LIBRARY_IMPORT_MODULE[self.primary], set()).add(bare)
                else:
                    self.dims.add(bare)
        self.used |= _names_of_signature(fn)
        self.shaped += 1
        heads = f"{self.qualified[inf.library]}." if inf.library in self.qualified else ""
        return _format_def_stub(fn, inf, heads=heads, indent=indent)

    def _is_type_parameter(self, name: str) -> bool:
        return self._type_parameter(name) is not None

    def _type_parameter(self, name: str) -> ast.stmt | None:
        """The statement ``T = TypeVar("T")`` of the module."""
        parts = self.module.bound.get(name, [])
        for stmt in self.module.tree.body if len(parts) == 1 else []:
            if isinstance(stmt, ast.Assign) and parts[0] in stmt.targets and isinstance(stmt.value, ast.Call):
                return stmt if _last_name(stmt.value.func) in _TYPE_PARAMETERS else None
        return None

    def functions(self) -> list[str]:
        # A call of a name runs the last function of that name, and not under `@jax.vmap`.
        blocks: list[str] = []
        for name, fn in module_functions(self.module.tree).items():
            decorators = self._decorators(name, fn) if fn.lineno in self.by_line else None
            if decorators is not None:
                blocks.append("\n".join([*(f"@{decorator}" for decorator in decorators), self.signature(fn)]))
                self.here.add(name)
        return blocks

    def _decorators(self, name: str, fn: _Function) -> list[str] | None:
        """The decorators that the stub needs to give the function its attributes, None when it has to leave it out."""
        applied: list[ast.expr] = []
        defined = False
        for part in self.module.bound.get(name, []):
            defined = defined or part is fn
            if isinstance(part, ast.Name) and defined:  # `f = jax.jit(f, static_argnums=1)`
                call = next((
                    stmt.value for stmt in self.module.tree.body
                    if isinstance(stmt, ast.Assign) and any(part is sub for sub in ast.walk(stmt))
                ), None)
                if isinstance(call, ast.Call):
                    applied.insert(0, ast.Call(call.func, [], call.keywords) if call.keywords else call.func)
            elif isinstance(part, _Function) and any(_last_name(dec) == "overload" for dec in part.decorator_list):
                return None
        written: list[str] = []
        for decorator in [*applied, *fn.decorator_list]:
            if _last_name(decorator) not in _ADDS_ATTRIBUTES:
                continue
            called = decorator
            if isinstance(called, ast.Call):
                called = called.args[0] if _last_name(called.func) == "partial" else called.func
            if self.module.dotted(called) != "jax.jit":  # mypy knows its attributes, and the plugin its calls
                return None
            self.used |= _names_in(decorator)
            written.append(ast.unparse(decorator))
        return written

    def classes(self) -> list[str]:
        """Each class that the stub can write, also one with no inferred method.

        A class of another module can have it as a base, and ``Literal[Mode.A]``
        and a ``match`` of all members need the members of an enum.
        """
        write = {"class": self._class, "enum": self._enum, "fields": self._fields}
        blocks: list[str] = []
        for name, cls in self.module.classes.items():
            kind = self.module.kind(name)
            if kind is not None:
                self.used = self.used.union(*map(_names_in, [*cls.bases, *(kw.value for kw in cls.keywords)]))
                self.here.add(name)
                blocks.append(write[kind](cls))
        return blocks

    def _fields(self, cls: ast.ClassDef) -> str:
        fields = [part for part in cls.body if isinstance(part, ast.AnnAssign)]
        self.used = self.used.union(*(_names_in(part.annotation) for part in fields))
        head = ", ".join([*map(ast.unparse, cls.bases), *(ast.unparse(kw) for kw in cls.keywords)])
        lines = [
            f"    {ast.unparse(part.target)}: {ast.unparse(part.annotation)}" + (" = ..." if part.value else "")
            for part in fields
        ]
        return "\n".join([f"class {cls.name}({head}):", *(lines or ["    pass"])])

    def _enum(self, cls: ast.ClassDef) -> str:
        lines = [f"class {cls.name}({', '.join(map(ast.unparse, cls.bases))}):"]
        members = [pair for part in cls.body for pair in bindings(part)]
        names = [name for name, _ in members]
        values = {
            name for part in cls.body if isinstance(part, (ast.Assign, ast.AnnAssign)) and _is_member_value(part.value)
            for name in bound_names(part)
        }
        for name, member in members:
            if name in values and not name.startswith("_"):
                lines.append(f"    {name} = ...")
            elif names.count(name) == 1 and (method := self._method(member)) is not None:
                lines += method
            elif name not in ("__init__", "__new__", "__doc__", "__slots__"):
                lines.append(f"    {name}: Any")
        lines += [f"    {name}: Any" for name in sorted(_attributes_set(cls) - set(names))]
        return "\n".join([*lines, *(["    pass"] if len(lines) == 1 else [])])

    def _method(self, member: ast.AST) -> list[str] | None:
        """A method with an inferred signature, None when the stub does not state it."""
        if not isinstance(member, _Function) or member.lineno not in self.by_line:
            return None
        decorators = _written_decorators(member)
        if decorators is None:
            return None
        return [*(f"    @{decorator}" for decorator in decorators), self.signature(member, "    ")]

    def _class(self, cls: ast.ClassDef) -> str:
        bases = [text for text in map(ast.unparse, cls.bases) if text != "object"]
        if cls.decorator_list:
            bases.append("Any")  # for what the decorator adds, such as the fields of a `@dataclass`
        bases += [ast.unparse(kw) for kw in cls.keywords]
        lines: list[str] = []
        complete = not bases and not _attributes_set(cls) and not _calls_setattr(cls)
        members = [pair for part in cls.body for pair in bindings(part)]
        names = [name for name, _ in members]
        if cls.decorator_list:
            lines.append("    __match_args__: Any")  # `case Point(x, y)`: the decorator can give the class one
        lenient = bool(cls.decorator_list) or "__new__" in names
        if lenient:
            names.append("__init__")
        for name in dict.fromkeys(names):
            member = next((part for other, part in members if other == name), cls)
            method = self._method(member) if names.count(name) == 1 else None
            if method is not None:
                lines += method
                continue
            complete = False
            if name == "__init__":
                plain = isinstance(member, _Function) and not member.decorator_list and names.count(name) == 1
                lines.append(self._plain(member) if plain else _ANY_INIT)
            elif isinstance(member, _Function) and name in _CALLED_BY_NAME:
                returns = "None" if name == "__init_subclass__" else "Any"
                lines.append(f"    def {name}(self, *args: Any, **kwargs: Any) -> {returns}: ...")
            elif name not in ("__getattr__", "__setattr__", "__new__", "__slots__", "__doc__", "__match_args__"):
                lines.append(f"    {name}: Any")
        if not complete or not lines:
            lines.append(_ANY_ATTRIBUTE)
        return "\n".join([f"class {cls.name}({', '.join(bases)}):" if bases else f"class {cls.name}:", *lines])

    def _plain(self, fn: _Function) -> str:
        """A method as the source has it, with no inferred type."""
        self.used |= _names_of_signature(fn)
        return _format_def_stub(fn, InferredFunction(fn.name, fn.name, fn.lineno), indent="    ")

    def render(self, *, always: bool) -> str:
        module = self.module
        blocks = [*self.functions(), *self.classes()]
        if not self.shaped and not always:
            return ""
        exported = module.exported()
        parameters: list[str] = []
        for name in module.bound:
            stmt = self._type_parameter(name)
            if stmt is not None and name not in self.here:
                parameters.append(ast.unparse(stmt))
                self.used |= _names_in(stmt)
                self.here.add(name)
        parameters += [f'{dim} = TypeVar("{dim}", bound=int)' for dim in sorted(self.dims - self.here)]
        header = [f"from {name} import {', '.join(sorted(self.needed[name]))}" for name in sorted(self.needed)]
        header += [f"import {LIBRARY_IMPORT_MODULE[lib]} as {alias}" for lib, alias in self.qualified.items()]
        taken = self.here.union(self.dims, *self.needed.values())
        imports, imported, hidden = self._imports((exported | self.used) - taken, exported)
        header += [line for line in imports if line not in header]

        unseen = module.unseen_star()
        others = module.bound.keys() & (exported | self.used)
        if not module.stars:
            others |= {
                name for name in exported if f"{module.name}.{name}" not in module.others  # `__all__` can list a module
            }
        values = sorted(others - taken - imported - {"Any", "TypeVar"})
        # `__all__` makes an import of a stub visible to callers, and holds back what the stub needs for itself.
        public = exported & taken.union(imported, values) | hidden
        if module.stars:
            public |= exported
        lists = f"[{', '.join(repr(name) for name in sorted(public))}]"
        if unseen is not None:
            header.append(ast.unparse(ast.ImportFrom(unseen.module, [ast.alias("__all__", "__all__")], unseen.level)))
        body = [
            f"__all__ {'=' if unseen is None else '+='} {lists}".replace("'", '"'),
            "\n".join(f"{name}: Any" for name in values),
            *blocks,
            _ANY_NAME,
        ]
        header.insert(0, "from typing import Any, TypeVar" if self.dims else "from typing import Any")
        return "\n\n".join(part for part in ("\n".join([_HEADER, *header, *parameters]), *body) if part) + "\n"

    def _imports(self, wanted: set[str], exported: set[str]) -> tuple[list[str], set[str], set[str]]:
        """The imports that bind the names in ``wanted``, the names they bind, and those that callers do not see yet.

        A stub shows ``from a import b as b`` to its callers, and nothing of ``import a as b``.
        """
        lines: list[str] = []
        found: set[str] = set()
        hidden: set[str] = set()
        by_import = {name for name in wanted if self.module.imported(name) is not None}
        for stmt in dict.fromkeys(part for parts in self.module.bound.values() for part in parts):
            if not isinstance(stmt, (ast.Import, ast.ImportFrom)):
                continue
            names: list[ast.alias] = []
            for alias in stmt.names:
                name = _bound_by(alias, stmt)
                if name not in by_import:
                    continue
                if name not in exported and name == alias.name:
                    alias = ast.alias(name, name)
                elif name not in exported:
                    hidden.add(name)
                names.append(alias)
                found.add(name)
            if names:
                whole = isinstance(stmt, ast.Import)
                part = ast.Import(names) if whole else ast.ImportFrom(stmt.module, names, stmt.level)
                lines.append(ast.unparse(part))
        lines += [ast.unparse(star) for star in self.module.stars]
        return lines, found, hidden


def _bound_by(alias: ast.alias, stmt: ast.Import | ast.ImportFrom) -> str:
    return alias.asname or (alias.name.partition(".")[0] if isinstance(stmt, ast.Import) else alias.name)


def _is_member_value(value: ast.expr | None) -> bool:
    """Whether a name in the body of an enum that gets ``value`` is a member."""
    if isinstance(value, ast.Call):
        return _last_name(value.func) not in ("nonmember", "property", "staticmethod", "classmethod", "partialmethod")
    return value is not None and not isinstance(value, ast.Lambda)


def render_stub(
    src: str,
    inferred_list: list[InferredFunction],
    *,
    module: SourceModule | None = None,
    always: bool = False,
) -> str:
    """Render a ``.pyi`` stub for the module ``src``, with the inferred functions and methods.

    ``module`` is ``src`` as a part of a repository. With it the stub knows
    the classes and the names that ``src`` imports from its other files.
    Returns ``""`` when the stub would state no inferred signature, unless
    ``always``: mypy finds the stubs in a package only when the package
    itself has one.
    """
    return _Stub(module or SourceModule(ast.parse(src)), inferred_list).render(always=always)


def _attributes_set(cls: ast.ClassDef) -> set[str]:
    """The attributes that methods can set and the body does not show: `self.w = w`."""
    return {sub.attr for sub in ast.walk(cls) if isinstance(sub, ast.Attribute) and isinstance(sub.ctx, ast.Store)}


def _calls_setattr(cls: ast.ClassDef) -> bool:
    return any(isinstance(sub, ast.Name) and sub.id == "setattr" for sub in ast.walk(cls))


def _written_decorators(fn: _Function) -> list[str] | None:
    """The decorators of a method for the stub, None when it has to leave the method out.

    One of them can give a call another shape, or give the method attributes.
    """
    names = [_last_name(dec) for dec in fn.decorator_list]
    known = _WRITTEN_DECORATORS | _IGNORED_DECORATORS
    others = [dec for dec, name in zip(fn.decorator_list, names) if name not in known]
    plain = ast.FunctionDef(fn.name, fn.args, fn.body, others)
    if not keeps_calls(plain) or _ADDS_ATTRIBUTES & set(names):
        return None
    return [name for name in names if name in _WRITTEN_DECORATORS]

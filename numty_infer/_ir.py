"""Pure-data intermediate representation for inferred shape signatures.

Kept free of mypy and AST nodes so the solver and the source rewriter
communicate solely through plain serializable values.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Heads exported by `numty`, `numty.jax`, and `numty.torch`. `numty.array_api` has no `F16` and no `Intp`.
VALID_DTYPES: frozenset[str] = frozenset({
    "F64", "F32", "F16",
    "I64", "I32", "I16", "I8",
    "U8", "U16", "U32", "U64",
    "Intp", "Bool", "C64", "C128",
    "Floating", "Integer",
})

LIBRARY_IMPORT_MODULE: dict[str, str] = {
    "numpy": "numty",
    "jax": "numty.jax",
    "torch": "numty.torch",
    "mlx": "numty.mlx",
    "array-api-strict": "numty.array_api",
}

# `mx.float32` and the other MLX element types, by head. `bfloat16` has none.
MLX_DTYPE_TO_HEAD: dict[str, str] = {
    "float64": "F64", "float32": "F32", "float16": "F16",
    "int64": "I64", "int32": "I32", "int16": "I16", "int8": "I8",
    "uint64": "U64", "uint32": "U32", "uint16": "U16", "uint8": "U8",
    "bool_": "Bool", "complex64": "C64",
}

TORCH_DTYPE_TO_HEAD: dict[str, str] = {
    "float64": "F64",
    "double": "F64",
    "float32": "F32",
    "float": "F32",
    "float16": "F16",
    "half": "F16",
    "int64": "I64",
    "long": "I64",
    "int32": "I32",
    "int": "I32",
    "int16": "I16",
    "short": "I16",
    "int8": "I8",
    "uint8": "U8",
    "bool": "Bool",
    "complex64": "C64",
    "cfloat": "C64",
    "complex128": "C128",
    "cdouble": "C128",
}

# Ready-made dim TypeVars exported by `numty` (`from numty import batch, ...`).
PRELUDE_DIMS: frozenset[str] = frozenset({
    "batch", "channel", "classes", "depth", "features", "head",
    "height", "hid", "hidden", "inp", "out", "seq", "width",
})

# Numpy dtype names -> numty head name (used when inferring from constructors).
# No complex types: `numty` and `numty.jax` have no heads for them.
NUMPY_DTYPE_TO_HEAD: dict[str, str] = {
    "float64": "F64",
    "float32": "F32",
    "float16": "F16",
    "int64": "I64",
    "int32": "I32",
    "int16": "I16",
    "int8": "I8",
    "uint8": "U8",
    "uint16": "U16",
    "uint32": "U32",
    "uint64": "U64",
    "intp": "Intp",
    "bool": "Bool",
    "bool_": "Bool",
    "float": "F64",
    "int": "I64",
    "half": "F16",
    "single": "F32",
    "double": "F64",
}

# Type codes of NumPy, as in `np.zeros(3, "f4")`.
NUMPY_CODE_TO_HEAD: dict[str, str] = {
    "f2": "F16", "f4": "F32", "f8": "F64", "i1": "I8", "i2": "I16", "i4": "I32", "i8": "I64",
    "u1": "U8", "u2": "U16", "u4": "U32", "u8": "U64", "b1": "Bool", "?": "Bool",
}

# In place of a head: the source states an element type, and it is not known which one.
# Unlike None, `--default-dtype` must not fill it in.
UNKNOWN_DTYPE = "?"

_FLOAT_HEADS = frozenset({"F16", "F32", "F64", "Floating"})
_INT_HEADS = frozenset({"I8", "I16", "I32", "I64", "U8", "U16", "U32", "U64", "Intp", "Integer"})


def join_dtype_heads(heads: set[str]) -> str | None:
    """Least upper bound of observed dtype heads, or None when incompatible."""
    if not heads:
        return None
    if UNKNOWN_DTYPE in heads:
        return UNKNOWN_DTYPE
    if len(heads) == 1:
        return next(iter(heads))
    if heads <= _FLOAT_HEADS:
        return "Floating"
    if heads <= _INT_HEADS:
        return "Integer"
    return None


def is_int_token(dim: str) -> bool:
    """Whether a dim token is a non-negative integer literal."""
    return dim.isdigit()


def is_bare_name(dim: str) -> bool:
    """Whether a dim token is a single symbolic dim name (not ``int`` or a formula)."""
    return dim != "int" and dim.isidentifier()


@dataclass(frozen=True, slots=True)
class ArraySpec:
    """One inferred array annotation: a numty head and its dim tokens."""

    head: str
    dims: tuple[str, ...]
    optional: bool = False  # a parameter whose default is None

    def format(self) -> str:
        """The annotation: ``F64["n m"]``, or ``F64["n m"] | None``."""
        return self._array() + (" | None" if self.optional else "")

    def _array(self) -> str:
        """Render as valid numty annotation syntax.

        - 0-d: ``F64[()]``
        - all integer literals: ``F64[3, 4]`` or ``F64[3]``
        - 1-d bare name / ``int``: ``F64[hid]`` or ``F64[int]``
        - 1-d linear formula: ``F64["n-1"]``
        - 2-d+ with names/formulas: ``F64["batch features"]``
        """
        if not self.dims:
            return f"{self.head}[()]"
        if all(is_int_token(d) for d in self.dims):
            return f"{self.head}[{', '.join(self.dims)}]"
        if len(self.dims) == 1:
            d = self.dims[0]
            if d == "int" or is_bare_name(d):
                return f"{self.head}[{d}]"
            return f'{self.head}["{d}"]'
        return f'{self.head}["{" ".join(self.dims)}"]'

    def one_d_bare_name(self) -> str | None:
        """The bare dim name needing declaration/import if this is a 1-d named spec."""
        if len(self.dims) == 1 and is_bare_name(self.dims[0]):
            return self.dims[0]
        return None

    def to_dict(self) -> dict[str, Any]:
        return {"head": self.head, "dims": list(self.dims), "annotation": self.format()}


@dataclass(frozen=True, slots=True)
class InferredFunction:
    """Inferred boundary signature for one function or method."""

    name: str
    qualname: str
    lineno: int
    library: str = "numpy"
    params: dict[str, ArraySpec] = field(default_factory=dict)
    returns: ArraySpec | None = None
    guard_notes: tuple[str, ...] = ()
    complete: bool = True
    skipped_reason: str | None = None

    @property
    def has_edits(self) -> bool:
        return bool(self.params or self.returns is not None)

    @property
    def import_module(self) -> str:
        return LIBRARY_IMPORT_MODULE.get(self.library, "numty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "qualname": self.qualname,
            "lineno": self.lineno,
            "library": self.library,
            "params": {k: v.to_dict() for k, v in self.params.items()},
            "returns": self.returns.to_dict() if self.returns is not None else None,
            "guard_notes": list(self.guard_notes),
            "complete": self.complete,
            "skipped_reason": self.skipped_reason,
        }


@dataclass(slots=True)
class InferResult:
    """Outcome of running ``infer_source`` on one Python source string."""

    source_out: str
    diff: str
    functions: list[InferredFunction] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "functions": [fn.to_dict() for fn in self.functions],
            "warnings": list(self.warnings),
            "changed": bool(self.diff),
        }

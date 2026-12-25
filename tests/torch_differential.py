"""Differential oracle for torch: numty's static answer against what torch returns.

The NumPy oracle (tests/differential.py) generates NumPy expressions.
torch spells most of them otherwise (`cat` for `concatenate`, `dim=` for
`axis=`, `permute` for `transpose`), so each concrete expression is
rewritten as the torch text that calls the same operation (`to_torch`),
and dropped where torch has none. This module asks mypy+numty for the
type of that text and evaluates it with torch. The two must agree:

- a shape or dtype numty claims must be the one torch produces;
- an expression torch rejects must not get a fully concrete type with
  no diagnostic;
- an expression torch accepts must not draw a numty shape error.

A call torch answers with `NotImplementedError` is not compared: the
operation has no kernel for that element type on this device (`bool @
bool` on the CPU), which is no rule of shapes or of dtypes. An older
torch (2.6) says the same with a `RuntimeError` (`"gt_cpu" not
implemented for 'ComplexFloat'`), which is read the same way.

The torch text need not compute what the NumPy text did: a default
float is float32 here and float64 there. Only numty's answer for the
torch text is compared, with torch's.

An expression that is not a call the plugin solves keeps the type of
torch's stubs (`torch.Tensor`), which claims nothing; it is counted as
unclaimed, not failed.

Used by tests/test_torch.py; run it by hand for a longer hunt:

    PYTHONPATH=. python -m tests.torch_differential --seeds 1-20 --count 400
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
import warnings
from collections import Counter
from pathlib import Path

from tests.differential import (
    _ASSERTING_CODES, INTERNAL_MARK, Node, _eval_dim, dtype_names, generate, parse_type, run_mypy,
)
from tests.jax_differential import Claim, Report
from tests.jax_differential import Finding as _Finding

# What torch raises for shapes and element types it refuses. Its own
# errors are mostly RuntimeError.
_SHAPE_ERRORS = (ValueError, IndexError, TypeError, RuntimeError)
# No kernel for the element type, as older releases word it in a RuntimeError.
_NO_KERNEL = re.compile(r'^"\w+" not implemented for \'\w+\'')

# NumPy functions by the torch function of the same meaning, and the
# keywords torch names otherwise.
_KEYWORDS = {"axis": "dim", "keepdims": "keepdim"}
_FUNCTIONS: dict[str, tuple[str, dict[str, str]]] = {
    **{name: (name, {}) for name in (
        "zeros", "ones", "empty", "full", "eye", "arange", "zeros_like", "ones_like", "full_like",
        "reshape", "ravel", "swapaxes", "squeeze", "broadcast_to", "tile", "roll", "rot90", "stack", "vstack",
        "hstack", "dstack", "column_stack", "tril", "triu", "diag", "where", "matmul", "dot", "inner", "outer",
        "kron", "einsum", "sum", "prod", "mean", "std", "var", "all", "any", "argmax", "argmin", "cumsum",
        "cumprod", "count_nonzero", "nansum", "nanmean", "argsort", "argwhere", "fliplr", "flipud", "trace",
        "real", "imag", "sort", "nonzero", "isin", "diff", "vdot", "cross", "median", "nanmedian",
    )},
    "linspace": ("linspace", {"num": "steps"}),
    "transpose": ("permute", {"axes": "dims"}),
    "permute_dims": ("permute", {"axes": "dims"}),
    "moveaxis": ("movedim", {}),
    "expand_dims": ("unsqueeze", {}),
    "repeat": ("repeat_interleave", {}),
    "flip": ("flip", {"axis": "dims"}),
    "concatenate": ("cat", {}),
    "concat": ("cat", {}),
    "diagonal": ("diagonal", {"axis1": "dim1", "axis2": "dim2"}),
    "clip": ("clamp", {"a_min": "min", "a_max": "max"}),
    "tensordot": ("tensordot", {"axes": "dims"}),
    "max": ("amax", {}),
    "amax": ("amax", {}),
    "min": ("amin", {}),
    "amin": ("amin", {}),
    "around": ("round", {}),
    "round": ("round", {}),
    "take_along_axis": ("take_along_dim", {}),
    "diff": ("diff", {}),
    "rot90": ("rot90", {"axes": "dims"}),
    "array": ("tensor", {}),
    "asarray": ("as_tensor", {}),
    # Ufuncs torch has under another name.
    "power": ("pow", {}),
    "mod": ("remainder", {}),
    "invert": ("bitwise_not", {}),
    "conjugate": ("conj", {}),
    "left_shift": ("bitwise_left_shift", {}),
    "right_shift": ("bitwise_right_shift", {}),
}
# The ufuncs torch has under NumPy's own name.
_SAME_UFUNCS = (
    "absolute", "negative", "positive", "exp", "exp2", "expm1", "log", "log2", "log10", "log1p", "sqrt", "square",
    "sin", "cos", "tan", "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh", "arcsinh", "arccosh", "arctanh",
    "floor", "ceil", "trunc", "sign", "reciprocal", "isnan", "isinf", "isfinite", "logical_not", "signbit",
    "deg2rad", "rad2deg", "add", "subtract", "multiply", "divide", "true_divide", "floor_divide", "remainder",
    "fmod", "maximum", "minimum", "fmax", "fmin", "arctan2", "hypot", "copysign", "logaddexp", "logaddexp2",
    "greater", "greater_equal", "less", "less_equal", "not_equal", "logical_and", "logical_or", "logical_xor",
    "bitwise_and", "bitwise_or", "bitwise_xor", "abs", "conj", "isreal", "float_power", "gcd", "lcm", "heaviside",
    "ldexp", "nextafter", "sinc", "isneginf", "isposinf", "bitwise_not", "angle",
)
_FUNCTIONS.update({name: (name, {}) for name in _SAME_UFUNCS})
_FUNCTIONS["equal"] = ("eq", {})

_METHODS: dict[str, tuple[str, dict[str, str]]] = {
    **{name: (name, {}) for name in (
        "sum", "prod", "mean", "std", "var", "all", "any", "argmax", "argmin", "cumsum", "cumprod", "reshape",
        "ravel", "flatten", "swapaxes", "squeeze", "dot", "round", "conj", "nonzero", "diagonal", "trace", "argsort",
        "max", "min",
    )},
    "transpose": ("permute", {"axes": "dims"}),
    "repeat": ("repeat_interleave", {}),
    "astype": ("to", {}),
    "clip": ("clamp", {}),
    "copy": ("clone", {}),
}
_ATTRIBUTES = {"T": "T", "mT": "mT", "shape": "shape", "ndim": "ndim", "real": "real", "imag": "imag"}
_DTYPES = frozenset({
    "float16", "float32", "float64", "int8", "int16", "int32", "int64", "uint8", "complex64", "complex128",
})


_BUILTIN_DTYPES = {"bool": "bool", "int": "int64", "float": "float64", "complex": "complex128"}


class Finding(_Finding):
    def __str__(self) -> str:
        return f"{self.kind}: {self.expr}\n    numty: {self.static}\n    torch: {self.runtime}"


class _NoTorch(Exception):
    """The expression has no torch reading."""


class _ToTorch(ast.NodeTransformer):
    """A NumPy expression as torch text. Raises `_NoTorch` where torch has no such call."""

    def __init__(self) -> None:
        self.leaves = 0

    @staticmethod
    def _np(node: ast.AST) -> str | None:
        """`zeros` for `np.zeros`, None for anything else."""
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "np":
            return node.attr
        return None

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        name = self._np(node)
        if name is not None:
            if name in _DTYPES:
                return ast.Attribute(ast.Name("torch", ast.Load()), name, ast.Load())
            if name == "bool_":
                return ast.Attribute(ast.Name("torch", ast.Load()), "bool", ast.Load())
            raise _NoTorch(name)
        if node.attr == "size":
            return ast.Call(ast.Attribute(self.visit(node.value), "numel", ast.Load()), [], [])
        if node.attr not in _ATTRIBUTES:
            raise _NoTorch(node.attr)
        return ast.Attribute(self.visit(node.value), _ATTRIBUTES[node.attr], ast.Load())

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id in _BUILTIN_DTYPES:
            # `dtype=bool`, `.astype(float)`: torch's stubs take its own dtypes only.
            return ast.Attribute(ast.Name("torch", ast.Load()), _BUILTIN_DTYPES[node.id], ast.Load())
        if node.id not in ("None", "True", "False", "divmod", "abs", "len"):
            raise _NoTorch(node.id)
        return node

    def _keywords(self, node: ast.Call, renames: dict[str, str]) -> list[ast.keyword]:
        out = []
        for keyword in node.keywords:
            if keyword.arg is None or keyword.arg in ("out", "order", "subok", "like", "casting", "where", "copy"):
                raise _NoTorch(str(keyword.arg))
            name = renames.get(keyword.arg, _KEYWORDS.get(keyword.arg, keyword.arg))
            out.append(ast.keyword(name, self.visit(keyword.value)))
        return out

    def visit_Call(self, node: ast.Call) -> ast.AST:
        name = self._np(node.func)
        if name is not None:
            if name not in _FUNCTIONS:
                raise _NoTorch(name)
            torch_name, renames = _FUNCTIONS[name]
            call = ast.Call(
                ast.Attribute(ast.Name("torch", ast.Load()), torch_name, ast.Load()),
                [self.visit(arg) for arg in node.args], self._keywords(node, renames),
            )
            if name in ("zeros", "ones", "empty", "eye") and not any(k.arg == "dtype" for k in call.keywords):
                # A leaf with no dtype is float32 here. Every third is made
                # float64, so both widths meet every operation.
                self.leaves += 1
                if self.leaves % 3 == 0 and len(call.args) < 2:
                    call.keywords.append(ast.keyword("dtype", ast.parse("torch.float64", mode="eval").body))
            return call
        if isinstance(node.func, ast.Attribute):
            method = node.func.attr
            if method not in _METHODS or self._np(node.func.value) is not None:
                raise _NoTorch(method)
            torch_name, renames = _METHODS[method]
            return ast.Call(
                ast.Attribute(self.visit(node.func.value), torch_name, ast.Load()),
                [self.visit(arg) for arg in node.args], self._keywords(node, renames),
            )
        if isinstance(node.func, ast.Name) and node.func.id in ("abs", "len"):
            return ast.Call(node.func, [self.visit(arg) for arg in node.args], [])
        raise _NoTorch(ast.unparse(node.func))


def to_torch(expr: str) -> str | None:
    """A generated NumPy expression as torch text, None when it has no torch reading."""
    try:
        tree = ast.parse(expr, mode="eval")
        made = _ToTorch().visit(tree)
    except (_NoTorch, SyntaxError):
        return None
    return ast.unparse(ast.fix_missing_locations(made))


def claim_of(node: Node, carrier: str = "numty.torch.Tensor") -> Claim | None:
    if node.name != carrier or len(node.args) != 2:
        return None
    shape, dtype = node.args
    dims: list[int | None] | None = None
    if shape.name in ("tuple", "builtins.tuple"):
        if len(shape.args) == 1 and shape.args[0].name == "()":
            dims = []
        else:
            dims = []
            for arg in shape.args:
                if arg.name == "..." or arg.name.startswith(("Unpack", "*")):
                    dims = None
                    break
                if arg.name == "Literal" and arg.args and arg.args[0].name.lstrip("-").isdigit():
                    dims.append(int(arg.args[0].name))
                elif not arg.args:
                    dims.append(_eval_dim(arg.name, {}))
                else:
                    dims.append(None)
    names = None
    if dtype.name == "numpy.dtype" and len(dtype.args) == 1:
        names = dtype_names(dtype.args[0])
    return Claim(dims, names)


def _describe(value: object) -> str:
    import torch

    if isinstance(value, BaseException):
        return f"raises {type(value).__name__}: {str(value)[:120]}"
    if isinstance(value, torch.Tensor):
        return f"shape {tuple(value.shape)}, dtype {str(value.dtype)[6:]}"
    if isinstance(value, (tuple, list)):
        return f"{type(value).__name__} of " + ", ".join(_describe(v) for v in value[:4])
    return f"{type(value).__name__} {value!r}"[:80]


def evaluate(expr: str) -> object:
    import numpy as np
    import torch
    import torch.nn.functional as F

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return eval(expr, {"torch": torch, "nn": torch.nn, "F": F, "np": np})
        except Exception as exc:  # the exception is the answer
            return exc


_SIZE = re.compile(r"^(?:Literal\[(-?\d+)\]\??|int)$")


def _compare(node: Node, value: object) -> str | None:
    import numpy as np
    import torch

    claim = claim_of(node)
    if claim is not None:
        if not isinstance(value, torch.Tensor):
            return "WRONG_KIND"
        shape = tuple(value.shape)
        if claim.dims is not None and (
            len(claim.dims) != len(shape) or any(d is not None and d != s for d, s in zip(claim.dims, shape))
        ):
            return "WRONG_SHAPE"
        if claim.dtypes is not None and str(value.dtype)[6:] not in claim.dtypes:
            return "WRONG_DTYPE"
        return None
    claim = claim_of(node, "numpy.ndarray")
    if claim is not None:
        # `x.numpy()`: the array's shape and dtype are the tensor's.
        if not isinstance(value, np.ndarray):
            return "WRONG_KIND"
        if claim.dims is not None and (
            len(claim.dims) != value.ndim or any(d is not None and d != s for d, s in zip(claim.dims, value.shape))
        ):
            return "WRONG_SHAPE"
        if claim.dtypes is not None and value.dtype.name not in claim.dtypes:
            return "WRONG_DTYPE"
        return None
    literal = _literal(node)
    if literal is not None:
        # `x.size(0)`, `x.dim()`, `x.numel()`: an int numty names.
        return None if type(value) is int and value == literal else "WRONG_VALUE"
    if isinstance(value, torch.Size):
        # `x.shape`: a tuple of sizes, each a literal or `int`.
        if node.name in ("tuple", "builtins.tuple") and not any(a.name == "..." for a in node.args):
            sizes = [a for a in node.args if not a.name.startswith("fallback=")]
            if len(sizes) == 1 and sizes[0].name == "()":
                sizes = []
            if len(sizes) != len(value):
                return "WRONG_SHAPE"
            for size, real in zip(sizes, value):
                named = _literal(size)
                if named is not None and named != real:
                    return "WRONG_SHAPE"
        return None
    if isinstance(value, (tuple, list)) and value and all(isinstance(v, torch.Tensor) for v in value):
        items = [a for a in node.args if not a.name.startswith("fallback=")]
        if node.name in ("tuple", "builtins.tuple") and len(items) == len(value):
            if not any(a.name == "..." for a in items):
                for sub, item in zip(items, value):
                    bad = _compare(sub, item)
                    if bad:
                        return bad
        elif node.name in ("list", "builtins.list") and len(items) == 1:
            for item in value:
                bad = _compare(items[0], item)
                if bad:
                    return bad
    return None


def _literal(node: Node) -> int | None:
    """The int a revealed `Literal[3]` or `Literal[3]?` names."""
    if node.name.rstrip("?") != "Literal" or len(node.args) != 1:
        return None
    text = node.args[0].name.rstrip("?")
    return int(text) if text.lstrip("-").isdigit() else None


def _claims_concrete(node: Node) -> bool:
    claim = claim_of(node) or claim_of(node, "numpy.ndarray")
    if claim is not None:
        return claim.concrete
    if _literal(node) is not None:
        return True
    items = [a for a in node.args if not a.name.startswith("fallback=")]
    return bool(items) and node.name in ("tuple", "builtins.tuple", "list", "builtins.list") and all(
        _claims_concrete(a) for a in items
    )


def render(exprs: list[str]) -> tuple[str, list[int]]:
    out = ["import numpy as np", "import torch", "import torch.nn as nn", "import torch.nn.functional as F"]
    lines: list[int] = []
    for expr in exprs:
        out.append(f"reveal_type({expr})")
        lines.append(len(out))
    return "\n".join(out) + "\n", lines


def check(exprs: list[tuple[str, str]], workdir: Path) -> Report:
    """Compare numty's answer with torch's for each (expression, family)."""
    source, lines = render([expr for expr, _ in exprs])
    reveals, errors, raw = run_mypy(source, workdir)
    findings: list[_Finding] = []
    counts: Counter[str] = Counter()
    unclaimed: list[str] = []
    for (expr, family), line in zip(exprs, lines):
        revealed = reveals.get(line)
        found = errors.get(line, [])
        if any(INTERNAL_MARK in err for err in found):
            findings.append(Finding("INTERNAL", expr, "; ".join(found), "", family))
            continue
        asserting = [e for e in found if any(f"[{code}]" in e for code in _ASSERTING_CODES)]
        value = evaluate(expr)
        if isinstance(value, BaseException) and (
            isinstance(value, NotImplementedError) or not isinstance(value, _SHAPE_ERRORS)
            or _NO_KERNEL.search(str(value)) is not None
            or str(value) == "ZeroDivisionError"  # an int divided by a zero among the values
        ):
            counts["not torch"] += 1  # no such function, or no kernel for the element type
            continue
        if isinstance(value, _SHAPE_ERRORS):
            if asserting:
                counts["error, both"] += 1
            elif revealed is not None and not found and _claims_concrete(parse_type(revealed)):
                findings.append(Finding("CLAIM_ON_ERROR", expr, revealed, _describe(value), family))
            else:
                counts["error, unclaimed"] += 1
            continue
        if asserting:
            findings.append(Finding("FALSE_POSITIVE", expr, "; ".join(asserting), _describe(value), family))
            continue
        if revealed is None:
            counts["no reveal"] += 1
            continue
        node = parse_type(revealed)
        bad = _compare(node, value)
        if bad:
            findings.append(Finding(bad, expr, revealed, _describe(value), family))
        elif _claims_concrete(node):
            counts["agree"] += 1
            counts[f"agree: {family}"] += 1
            counts[f"fn agree: {callee(expr)}"] += 1
        else:
            counts["unclaimed"] += 1
            counts[f"unclaimed: {family}"] += 1
            counts[f"fn unclaimed: {callee(expr)}"] += 1
            unclaimed.append(f"[{family}] {expr}  ->  {revealed}  (torch: {_describe(value)})")
    return Report(findings, counts, raw, unclaimed)


_CALLEE = re.compile(r"^(?:(?:torch|F|nn)\.((?:linalg\.|fft\.)?\w+)\(|.*?\)\.(\w+)\()")


def callee(expr: str) -> str:
    """The function or method an expression calls first, for the per-function table."""
    found = _CALLEE.match(expr)
    if found is None:
        return "(operator)"
    return found[1] or "." + found[2]


def torch_cases(seed: int, count: int) -> list[tuple[str, str]]:
    """(torch expression, family) for the concrete cases of one seed that have a torch reading."""
    cases: list[tuple[str, str]] = []
    for case in generate(seed, count, symbolic=False):
        text = to_torch(case.expr)
        if text is not None:
            cases.append((text, case.family))
    return cases


_LIBRARY_DTYPES = ("float32", "float16", "float64", "int64", "int32", "int8", "uint8", "bool", "complex64")
_LIBRARY_SHAPES = ("(3, 4)", "(5,)", "()", "(2, 0, 3)")


def library_cases() -> list[tuple[str, str]]:
    """The calls the generator of NumPy expressions cannot write.

    torch's own spellings (`view`, `permute`, `unsqueeze`, `x.size(0)`),
    `torch.nn` and `torch.nn.functional`, which have no NumPy twin, and
    the calls torch takes otherwise than NumPy that an earlier run of
    this oracle found.
    """
    from numty_plugin._torch import _ACTIVATIONS, _CASTS, _SAME_SHAPE_MODULES

    cases: list[tuple[str, str]] = []
    for name in sorted(_ACTIVATIONS):
        for dtype in ("float32", "float64", "int64", "bool"):
            for shape in _LIBRARY_SHAPES[:3]:
                x = f"torch.ones({shape}, dtype=torch.{dtype})"
                cases.append((f"F.{name}({x})", "functional"))
                if "softm" in name:
                    cases.append((f"F.{name}({x}, dim=0)", "functional"))
                    cases.append((f"F.{name}({x}, -1)", "functional"))
                cases.append((f"torch.{name}({x})", "functional"))
                cases.append((f"{x}.{name}()", "functional"))
    for module in sorted(_SAME_SHAPE_MODULES):
        name = module.rpartition(".")[2]
        for dtype in ("float32", "float64", "int64"):
            for shape in _LIBRARY_SHAPES[:3]:
                made = "nn.Threshold(0.1, 0.0)" if name == "Threshold" else f"nn.{name}()"
                cases.append((f"{made}(torch.ones({shape}, dtype=torch.{dtype}))", "module"))
    for dtype in _LIBRARY_DTYPES:
        wide = f"torch.ones((2, 4, 3), dtype=torch.{dtype})"
        square = f"torch.ones((3, 3), dtype=torch.{dtype})"
        vector = f"torch.ones((3,), dtype=torch.{dtype})"
        scalar = f"torch.ones((), dtype=torch.{dtype})"
        for cast in sorted(_CASTS):
            cases.append((f"{wide}.{cast}()", "cast"))
        for expr in (
            f"{wide}.view(8, 3)", f"{wide}.view(-1)", f"{wide}.view(2, -1)", f"{wide}.view((4, 6))",
            f"{wide}.view(5, 5)", f"{wide}.reshape(6, -1)", f"{wide}.reshape((3, 8))", f"{wide}.reshape(7, 2)",
            f"torch.reshape({wide}, (4, 6))", f"{wide}.permute(2, 0, 1)", f"{wide}.permute((1, 0, 2))",
            f"torch.permute({wide}, (2, 1, 0))", f"{wide}.permute(0, 1)", f"{wide}.transpose(0, 2)",
            f"{wide}.transpose(-1, -2)", f"torch.transpose({wide}, 1, 2)", f"{wide}.transpose(0, 3)",
            f"{square}.t()", f"{vector}.t()", f"{wide}.t()", f"{scalar}.t()", f"{wide}.T", f"{wide}.mT",
            f"{vector}.mT", f"{wide}.unsqueeze(0)", f"{wide}.unsqueeze(-1)", f"{wide}.unsqueeze(3)",
            f"{wide}.unsqueeze(5)", f"torch.unsqueeze({wide}, 1)", f"{scalar}.unsqueeze(0)",
            f"{wide}.squeeze()", f"{wide}.squeeze(0)", f"{wide}.unsqueeze(1).squeeze(1)",
            f"{wide}.unsqueeze(0).squeeze()", f"{wide}.squeeze(-1)", f"{scalar}.squeeze(0)",
            f"{wide}.flatten()", f"{wide}.flatten(1)", f"{wide}.flatten(0, 1)", f"{wide}.flatten(start_dim=1)",
            f"{wide}.flatten(1, 1)", f"torch.flatten({wide}, 1)", f"{wide}.flatten(2, 1)", f"{wide}.flatten(3)",
            f"{scalar}.flatten()", f"torch.flatten({wide}, end_dim=1)",
            f"{vector}.expand(4, 3)", f"{vector}.expand(2, -1)", f"{vector}.expand((5, 3))",
            f"{vector}.expand(4)", f"{wide}.expand(-1, -1, -1)", f"{wide}.expand(5, 2, 4, 3)",
            f"{vector}.repeat(2)", f"{vector}.repeat(2, 2)", f"{wide}.repeat(1, 2, 1)", f"{wide}.repeat(2)",
            f"{wide}.repeat((2, 1, 1))", f"{wide}.repeat_interleave(2, dim=1)", f"torch.tile({vector}, (2, 2))",
            f"{wide}.size()", f"{wide}.size(1)", f"{wide}.size(-1)", f"{wide}.size(dim=0)", f"{wide}.shape",
            f"{wide}.shape[0]", f"{wide}.shape[-1]", f"{wide}.dim()", f"{wide}.ndim", f"{wide}.numel()",
            f"{wide}.ndimension()", f"{wide}.nelement()", f"len({wide})", f"{scalar}.shape", f"{scalar}.dim()",
            f"torch.zeros({wide}.shape)", f"torch.zeros({wide}.size(0), 5)", f"{wide}.view({wide}.size(0), -1)",
            f"{wide}.reshape({wide}.shape[0], -1)", f"{wide}.new_zeros(2)",
            f"{wide}.sum()", f"{wide}.sum(0)", f"{wide}.sum(dim=1)", f"{wide}.sum(dim=(0, 2))",
            f"{wide}.sum(dim=-1, keepdim=True)", f"torch.sum({wide}, 1, True)", f"{wide}.sum(3)",
            f"{wide}.mean()", f"{wide}.mean(1)", f"{wide}.mean(dim=(1, 2))", f"{wide}.mean(-1, keepdim=True)",
            f"{wide}.prod()", f"{wide}.prod(1)", f"{wide}.std()", f"{wide}.std(1)", f"{wide}.var(dim=0)",
            f"{wide}.amax(1)", f"{wide}.amin(dim=(0, 1))", f"{wide}.amax()", f"{wide}.all()", f"{wide}.any(1)",
            f"{wide}.all(dim=2, keepdim=True)", f"{wide}.argmax()", f"{wide}.argmax(1)",
            f"{wide}.argmin(dim=-1, keepdim=True)", f"torch.argmax({wide}, dim=0)", f"{scalar}.argmax()",
            f"{wide}.max()", f"{wide}.max(1)", f"{wide}.max(dim=2, keepdim=True)", f"{wide}.max(1)[0]",
            f"{wide}.max(1)[1]", f"{wide}.max(1).values", f"{wide}.min(0).indices", f"torch.max({wide}, 1)",
            f"torch.max({wide})", f"torch.max({wide}, {vector})", f"{wide}.min()", f"{wide}.min(dim=1)",
            f"torch.min({wide}, {wide})", f"{wide}.max({vector})", f"{scalar}.max()", f"{scalar}.max(0)",
            f"{wide}.cumsum(1)", f"{wide}.cumsum(dim=-1)", f"torch.cumsum({wide}, 0)", f"{wide}.cumprod(2)",
            f"{scalar}.cumsum(0)", f"{wide}.count_nonzero()", f"{wide}.count_nonzero(1)", f"{wide}.argsort()",
            f"{wide}.argsort(1)", f"{wide}.nansum()", f"{wide}.nanmean(1)",
            f"torch.cat([{wide}, {wide}])", f"torch.cat([{wide}, {wide}], dim=1)", f"torch.cat(({wide}, {wide}), 2)",
            f"torch.cat([{wide}, {square}])", f"torch.cat([{wide}, {wide}], dim=3)",
            f"torch.cat([{wide}, torch.ones((2, 4, 3))], dim=0)", f"torch.cat([{vector}, torch.ones((0,))])",
            f"torch.stack([{wide}, {wide}])", f"torch.stack([{vector}, {vector}], dim=1)",
            f"torch.stack([{vector}, {vector}], dim=-1)", f"torch.stack([{wide}, {square}])",
            f"torch.vstack([{vector}, {vector}])", f"torch.hstack([{vector}, {vector}])",
            f"torch.concat([{vector}, {vector}])", f"torch.concatenate([{square}, {square}], dim=1)",
            f"{wide} @ {vector}", f"{vector} @ {wide}", f"{wide} @ {square}", f"{square} @ {wide}",
            f"torch.matmul({wide}, {vector})", f"{wide}.matmul({square})", f"torch.mm({square}, {square})",
            f"torch.mm({wide}, {square})", f"torch.bmm({wide}, {wide}.mT)", f"torch.bmm({wide}, {wide})",
            f"torch.mv({square}, {vector})", f"torch.dot({vector}, {vector})", f"torch.dot({square}, {vector})",
            f"torch.outer({vector}, {vector})", f"torch.inner({wide}, {vector})", f"torch.kron({square}, {square})",
            f"torch.einsum('bij,j->bi', {wide}, {vector})", f"torch.einsum('ii', {square})",
            f"torch.einsum('ij,jk->ik', {square}, {square})", f"torch.einsum('bij,bjk', {wide}, {wide})",
            f"torch.einsum('ii->i', {square})", f"torch.einsum('...j,j', {wide}, {vector})",
            f"{wide} + {vector}", f"{wide} - 1", f"{wide} * 2.5", f"{wide} / 2", f"{wide} // 2", f"{wide} % 2",
            f"{wide} ** 2", f"2 ** {vector}", f"{vector} ** {vector}", f"{wide} + 1j", f"1 + {wide}",
            f"2.5 * {wide}", f"{wide} / {vector}", f"{wide} + True", f"{wide} + {scalar}",
            f"{wide} + torch.ones(())", f"{wide} + torch.ones((), dtype=torch.float64)",
            f"{wide} * torch.ones((), dtype=torch.int64)", f"{wide} + torch.ones((3,), dtype=torch.float64)",
            f"{wide} + torch.ones((3,), dtype=torch.int8)", f"{wide} + torch.ones((3,), dtype=torch.uint8)",
            f"{wide} + torch.ones((3,), dtype=torch.float16)", f"{wide} + torch.ones((4,))", f"{wide} > 0",
            f"{wide} == {vector}", f"{wide} != 1", f"{wide} < {wide}", f"{wide} & {wide}", f"{wide} | True",
            f"{wide} ^ {wide}", f"~{vector}", f"-{vector}", f"+{vector}", f"abs({wide})", f"{wide}.abs()",
            f"torch.abs({wide})", f"{wide}.neg()", f"{wide}.exp()", f"torch.exp({wide})", f"{wide}.sqrt()",
            f"{wide}.log()", f"{wide}.sin()", f"{wide}.tanh()", f"torch.tanh({wide})", f"{wide}.floor()",
            f"{wide}.ceil()", f"{wide}.sign()", f"{wide}.square()", f"{wide}.reciprocal()", f"{wide}.isnan()",
            f"{wide}.logical_not()", f"torch.add({wide}, {vector})", f"torch.add({wide}, 1)",
            f"{wide}.add({vector})", f"{wide}.sub(1)", f"{wide}.mul({wide})", f"{wide}.div({vector})",
            f"torch.div({wide}, 2)", f"{wide}.pow(2)", f"torch.pow({wide}, {vector})", f"torch.pow(2, {vector})",
            f"torch.maximum({wide}, {vector})", f"{wide}.minimum({wide})", f"{wide}.eq({vector})",
            f"{wide}.gt(0)", f"torch.lt({wide}, {wide})", f"{wide}.logical_and({wide})",
            f"torch.floor_divide({wide}, 2)", f"torch.remainder({wide}, 2)", f"torch.atan2({wide}, {wide})",
            f"{wide}.add_(1)", f"{wide}.mul_(2)", f"{wide}.clamp_(0, 1)", f"{wide}.fill_(0)", f"{wide}.zero_()",
            f"{wide}.clone()", f"{wide}.detach()", f"{wide}.contiguous()", f"{wide}.cpu()",
            f"{wide}.requires_grad_(False)", f"{wide}.masked_fill({wide} > 0, 0)", f"{wide}.data",
            f"{wide}.to(torch.float64)", f"{wide}.to(torch.int32)", f"{wide}.to('cpu')",
            f"{wide}.to(dtype=torch.float16)", f"{wide}.to({vector})", f"{wide}.to(torch.ones(1).double())",
            f"{wide}.type_as(torch.ones(1))", f"{wide}.view_as(torch.ones(8, 3))", f"{vector}.expand_as({wide})",
            f"{wide}.reshape_as(torch.ones(6, 4))", f"{wide}.numpy()", f"{wide}.unsqueeze_(0)",
            f"{wide}[0]", f"{wide}[:, 1]", f"{wide}[..., 0]", f"{wide}[None]", f"{wide}[:, None, :, 1]",
            f"{wide}[1:, :2]", f"{wide}[::2]", f"{wide}[::-1]", f"{wide}[0, 0, 0]", f"{wide}[0, 0, 0, 0]",
            f"{wide}[5]", f"{wide}[:, 9]", f"{wide}[[0, 1]]", f"{wide}[[0, 1], [1, 2]]", f"{wide}[:, [0, 3]]",
            f"{wide}[torch.tensor([0, 1])]", f"{wide}[:, torch.tensor([0, 1, 2])]", f"{wide}[{wide} > 0]",
            f"{wide}[torch.ones(2, dtype=torch.bool)]", f"{wide}[torch.ones(3, dtype=torch.bool)]",
            f"{wide}[0, [1, 9]]", f"{wide}[..., [0, 3]]", f"{wide}[-1]", f"{wide}[:, -5]", f"{vector}[1:2]",
            f"{wide}[torch.tensor([[0, 1], [1, 0]])]", f"{wide}[0, torch.tensor([0, 1]), :2]",
            f"torch.where({wide} > 0, {wide}, {vector})", f"torch.where({wide} > 0, {wide}, 0)",
            f"torch.where({wide} > 0, 1.0, 0.0)", f"torch.where({wide} > 0)", f"{wide}.clamp(0, 1)",
            f"{wide}.clamp(min=0)", f"torch.clamp({wide}, max=1)", f"torch.clamp({wide}, 0.5, 1.5)",
            f"torch.clip({wide}, 0, 1)", f"{wide}.clamp()", f"torch.tril({square})", f"torch.triu({wide}, 1)",
            f"torch.tril({vector})", f"torch.diag({vector})", f"torch.diag({square})", f"torch.diag({wide})",
            f"torch.diagonal({wide})", f"torch.diagonal({wide}, 0, 1, 2)", f"{wide}.diagonal(dim1=-1, dim2=-2)",
            f"torch.flip({wide}, [0])", f"torch.flip({wide}, (0, 1))", f"{wide}.flip(0)", f"{wide}.flip(0, 2)",
            f"{wide}.flip(3)", f"torch.roll({wide}, 1)", f"torch.roll({wide}, 1, 0)",
            f"torch.roll({wide}, (1, 2), (0, 1))", f"{wide}.roll(1, 3)", f"torch.movedim({wide}, 0, -1)",
            f"{wide}.movedim((0, 1), (1, 0))", f"torch.swapaxes({wide}, 0, 1)", f"{wide}.swapdims(0, 2)",
            f"torch.broadcast_to({vector}, (4, 3))", f"torch.broadcast_to({vector}, (4, 4))",
            f"torch.zeros_like({wide})", f"torch.ones_like({wide}, dtype=torch.float64)",
            f"torch.full_like({wide}, 2)", f"torch.empty_like({wide})", f"torch.rand_like({wide}.float())",
            f"torch.from_numpy(np.ones((2, 3), dtype=np.{dtype if dtype != 'bool' else 'bool_'}))",
            f"torch.tensor(np.ones((2, 3), dtype=np.{dtype if dtype != 'bool' else 'bool_'}))",
            f"torch.as_tensor({wide})", f"torch.tensor([[1, 2], [3, 4]], dtype=torch.{dtype})",
            f"torch.arange(4, dtype=torch.{dtype})", f"torch.full((2, 2), 1, dtype=torch.{dtype})",
            f"torch.zeros(2, 3, dtype=torch.{dtype})", f"torch.eye(3, dtype=torch.{dtype})",
            f"torch.linspace(0, 1, 5, dtype=torch.{dtype})", f"torch.ravel({wide})", f"{wide}.ravel()",
            f"torch.argwhere({wide})", f"{wide}.nonzero()", f"{wide}.real", f"{wide}.imag", f"{wide}.H",
            f"{wide}.item()", f"{scalar}.item()", f"{wide}.tolist()", f"{wide}.softmax(dim=-1)",
            f"{wide}.log_softmax(1)", f"{wide}.relu()", f"{wide}.sigmoid()", f"F.softmax({wide}, dim=1)",
            f"F.one_hot({wide})", f"nn.Linear(3, 5)({wide})", f"nn.Flatten()({wide})",
            f"nn.Sequential(nn.Linear(3, 5), nn.ReLU())({wide})", f"nn.Softmax(dim=1)({wide})",
            f"nn.LayerNorm(3)({wide})", f"{wide}.sort()", f"{wide}.sort(1)", f"{wide}.topk(2)", f"{wide}.median()",
            f"{wide}.chunk(2)", f"{wide}.split(1)", f"{wide}.unbind()", f"torch.split({wide}, 2, dim=1)",
            f"{wide}.unbind(1)", f"{wide}.unbind(-1)", f"torch.unbind({wide}, dim=2)", f"{wide}.unbind(3)",
            f"{scalar}.unbind()", f"{wide}.sort(dim=-2)", f"{wide}.sort(3)", f"{wide}.sort().values",
            f"{wide}.sort(1).indices", f"torch.sort({wide}, 0)", f"{wide}.sort(descending=True)",
            f"{wide}.topk(2, dim=1)", f"{wide}.topk(5)", f"{wide}.topk(3).indices", f"torch.topk({wide}, 1, 0)",
            f"{wide}.topk(0)", f"{scalar}.topk(1)", f"{wide}.max(1).values.shape", f"{wide}.min(dim=0).indices.dtype",
            f"{wide}.new_zeros(2, 5)", f"{wide}.new_ones((3,))", f"{wide}.new_empty(0)", f"{wide}.new_full((2, 2), 1)",
            f"{wide}.new_zeros([4, 1])", f"{wide}.repeat_interleave(3)", f"{wide}.repeat_interleave(2, 0)",
            f"torch.repeat_interleave({wide}, 2, dim=-1)", f"{wide}.repeat_interleave(2, dim=3)",
            f"{wide}.nonzero().shape[1]", f"torch.nonzero({vector})", f"{wide}.nonzero(as_tuple=True)",
            f"{wide}.count_nonzero(dim=(0, 1))", f"torch.count_nonzero({wide})", f"torch.rand_like({wide})",
            f"torch.randn_like({wide})", f"torch.tensordot({wide}, {vector}, dims=1)",
            f"torch.tensordot({wide}, {square}, dims=([2], [0]))", f"torch.tensordot({wide}, {wide}, dims=0)",
            f"torch.tensordot({wide}, {vector}.double(), dims=1)", f"{wide}.softmax(3)", f"{wide}.softmax(-4)",
            f"F.softmax({wide}, dim=5)", f"F.log_softmax({vector}, dim=1)", f"{scalar}.softmax(0)",
            f"{scalar}.softmax(1)", f"F.softmax({wide}, -1)", f"{wide}.add_({vector})", f"{vector}.add_({wide})",
            f"{wide}.div_(2)", f"{wide}.sub_(1.5)", f"{wide}.mul_({wide}.double())", f"{wide}.pow_(2)",
            f"{wide}.clamp_(min=0)", f"{wide}.masked_fill_({wide} > 0, 1)", f"{wide}.copy_({vector})",
            f"{wide}.squeeze_()", f"{wide}.t_()", f"{wide}.relu_()", f"{wide}.sigmoid_()", f"{wide}.neg_()",
            f"{wide}.abs_()", f"{wide}.floor_()", f"{wide}.exp_()", f"{wide}.normal_()", f"{wide}.uniform_()",
            f"F.softmax({wide}, 0, dtype=torch.float64)", f"F.log_softmax({wide}, dim=1, dtype=torch.float64)",
            f"{wide}.softmax(0, dtype=torch.float16)", f"torch.softmax({wide}, dim=0, dtype=torch.float32)",
            f"torch.log_softmax({wide}, 0, dtype=torch.float64)", f"F.softmin({wide}, 0, dtype=torch.float64)",
            f"F.softmax({wide}, 0, dtype=None)", f"F.softmax({wide}, 5, dtype=torch.float64)",
            f"F.softmax({wide}, 0, dtype=torch.int64)",
        ):
            cases.append((expr, "library"))
    for expr in (
        "torch.zeros(2, 3)", "torch.zeros((2, 3))", "torch.zeros([2, 3])", "torch.zeros(4)", "torch.zeros(())",
        "torch.zeros(2, 3, dtype=torch.long)", "torch.ones(2, dtype=torch.double)", "torch.ones(2, dtype=float)",
        "torch.ones(2, dtype=int)", "torch.ones(2, dtype=bool)", "torch.ones(2, dtype=torch.cfloat)",
        "torch.ones(2, dtype=torch.half)", "torch.ones(2, dtype=torch.short)", "torch.ones(2, dtype=torch.int)",
        "torch.ones(2, dtype=torch.float)", "torch.empty(3, 0)", "torch.rand(2, 3)", "torch.randn(2, 3)",
        "torch.randn((4,))", "torch.rand(2, 3, dtype=torch.float64)", "torch.randn(2, dtype=torch.int32)",
        "torch.randint(0, 5, (2, 3))", "torch.randint(5, (4,))", "torch.randperm(5)", "torch.normal(0, 1, (2, 3))",
        "torch.randint(high=5, size=(2, 2))", "torch.randint(0, 5, (3,), dtype=torch.int32)", "torch.randperm(0)",
        "torch.randint(5, 2)", "F.one_hot(torch.tensor([[0, 1], [2, 0]]), num_classes=3)",
        "F.one_hot(torch.ones(2, dtype=torch.int32), 3)", "F.one_hot(torch.ones(2), 3)",
        "F.one_hot(torch.tensor([0, 1]), 0)", "F.one_hot(torch.tensor(1), 4)",
        "torch.tensor(np.ones((2, 3), dtype=np.float32)).sum(0)", "torch.as_tensor(np.ones((2, 3))) @ torch.ones(3)",
        "torch.as_tensor(np.ones((2, 3)), dtype=torch.float32)", "torch.tensor(np.float32(1.0))",
        "torch.arange(5)", "torch.arange(2, 10)", "torch.arange(2, 10, 3)", "torch.arange(0.0, 1.0, 0.25)",
        "torch.arange(5.0)", "torch.arange(start=2, end=10)", "torch.arange(end=4)", "torch.arange(10, step=2)",
        "torch.arange(0, 1, 0.1)", "torch.linspace(0, 1, 7)", "torch.linspace(0, 1, steps=3)",
        "torch.full((2, 3), 7)", "torch.full((2, 3), 7.0)", "torch.full((2,), True)", "torch.full((2, 2), 1j)",
        "torch.tensor([1, 2, 3])", "torch.tensor([[1.0, 2.0], [3.0, 4.0]])", "torch.tensor(3)",
        "torch.tensor(2.5)", "torch.tensor([True, False])", "torch.tensor([1, 2.5])", "torch.tensor([1j])",
        "torch.tensor([])", "torch.tensor([[1, 2], [3, 4]]).float()", "torch.tensor([1.0], dtype=torch.float64)",
        "torch.tensor([torch.ones((), dtype=torch.float64), 1.0])", "torch.tensor([np.float64(1.0)])",
        "torch.as_tensor([1.0, 2.0])", "torch.as_tensor(np.ones((2, 2)))", "torch.from_numpy(np.ones((2, 2)))",
        "torch.from_numpy(np.arange(3))", "torch.eye(3)", "torch.eye(2, 5)", "torch.eye(3, dtype=torch.int64)",
        "torch.ones(2, 3).sum()", "torch.ones(2, 3).mean(0)", "torch.ones(2, 3, dtype=torch.int32).sum()",
        "torch.ones(2, 3, dtype=torch.int8).sum(1)", "torch.ones(2, 3, dtype=torch.bool).sum(1)",
        "torch.ones(2, 3, dtype=torch.uint8).sum()", "torch.ones(2, 3, dtype=torch.int32).mean()",
        "torch.ones(2, 3, dtype=torch.int32).prod(0)", "torch.ones(2, 3, dtype=torch.int32).cumsum(0)",
        "torch.ones(2, 3, dtype=torch.int32) / 2",
        "torch.ones(3, dtype=torch.int32) / torch.ones(3, dtype=torch.int32)",
        "torch.ones(3, dtype=torch.int32) + 1.5", "torch.ones(3, dtype=torch.int8) + 300",
        "torch.ones(3, dtype=torch.uint8) - 1", "torch.ones(3, dtype=torch.uint8) + (-1)",
        "torch.ones(3, dtype=torch.int8) + torch.ones(3, dtype=torch.uint8)",
        "torch.ones(3, dtype=torch.int64) + torch.ones(3, dtype=torch.float16)",
        "torch.ones(3, dtype=torch.float16) + torch.ones(3, dtype=torch.float64)",
        "torch.ones(3, dtype=torch.float32) + torch.ones(3, dtype=torch.complex64)",
        "torch.ones(3, dtype=torch.float64) + torch.ones(3, dtype=torch.complex64)",
        "torch.ones(3, dtype=torch.float64) + 1j", "torch.ones(3) + 1j", "torch.ones(3, dtype=torch.bool) + 1",
        "torch.ones(3, dtype=torch.bool) + torch.ones(3, dtype=torch.bool)", "torch.ones(3, dtype=torch.bool) * 2.5",
        "torch.ones(3) // 2", "torch.ones(3) > 0", "torch.ones(3, dtype=torch.int32).float() / 2",
        "torch.ones(3).exp()", "torch.ones(3, dtype=torch.int32).exp()", "torch.ones(3, dtype=torch.int32).sqrt()",
        "torch.ones(3, dtype=torch.int32).floor()", "torch.ones(3, dtype=torch.bool).neg()",
        "torch.ones(3, dtype=torch.float64).sin()", "torch.ones(3, dtype=torch.int32).abs()",
        "torch.ones(3, dtype=torch.complex64).abs()", "torch.ones(3, dtype=torch.complex128).abs()",
        "torch.ones(3, dtype=torch.complex64).real", "torch.sqrt(torch.ones(3, dtype=torch.int64))",
        "torch.ones(2, 3) @ torch.ones(2)", "torch.ones(2, 3) @ torch.ones(3)", "torch.ones(2, 3) + torch.ones(4)",
        "torch.ones(2, 3) @ torch.ones(3, dtype=torch.float64)", "torch.ones(2, 3) @ torch.ones(3, dtype=torch.int64)",
        "torch.cat([torch.ones(2, 3), torch.ones(2, 4)])", "torch.cat([torch.ones(2, 3), torch.ones(2, 4)], dim=1)",
        "torch.cat([torch.ones(2), torch.ones(2, dtype=torch.float64)])",
        "torch.cat([torch.ones(2), torch.ones(2, dtype=torch.int64)])",
        "torch.stack([torch.ones(3), torch.ones(3, dtype=torch.int32)])",
        "torch.ones(2, 3).reshape(4, 2)", "torch.ones(2, 3).reshape(-1)", "torch.ones(2, 3).view(3, -1)",
        "torch.ones(2, 3).view(-1, -1)", "torch.ones(2, 0).view(-1, 0)", "torch.ones(2, 3).T", "torch.ones(2, 3).t()",
        "torch.ones(2, 3).unsqueeze(1).expand(2, 5, 3)", "torch.ones(2, 3).unsqueeze((0, 1))",
        "torch.ones(2, 3).squeeze(1)", "torch.ones(2, 1).squeeze(1)", "torch.ones(2, 1).squeeze(0)",
        "torch.ones(1, 2, 1).squeeze()", "torch.ones(2, 1, 1).squeeze((1, 2))", "torch.ones(2, 3)[..., None]",
        "torch.ones(2, 3)[:, ::-1]", "torch.ones(2, 3)[0][0]", "torch.ones(2, 3)[1, 2].item()",
        "torch.ones(2, 3).max(dim=1).values.shape", "torch.ones(2, 3).argmax(1).float()",
        "torch.ones(2, 3).long().float().double().half()", "torch.ones(2, 3).bool().sum()",
        "torch.ones(2, 3).to(torch.long) + torch.ones(3)", "torch.ones(2, 3).type(torch.float64)",
        "torch.ones(2, 3).softmax(-1).sum(-1)", "torch.ones(2, 3).log_softmax(dim=1).exp()",
        "F.relu(torch.ones(2, 3)) @ torch.ones(3, 4)", "F.dropout(torch.ones(2, 3), 0.5)",
        "F.normalize(torch.ones(2, 3), dim=1)", "F.gelu(torch.ones(2, 3, dtype=torch.float64))",
        "F.one_hot(torch.tensor([0, 1, 2]), 4)", "F.one_hot(torch.tensor([0, 1, 2]))",
        "F.linear(torch.ones(2, 3), torch.ones(5, 3))", "F.mse_loss(torch.ones(2, 3), torch.ones(2, 3))",
        "nn.Linear(3, 4)(torch.ones(2, 3))", "nn.Linear(3, 4)(torch.ones(5, 2, 3))",
        "nn.Linear(3, 4)(torch.ones(3))", "nn.Linear(3, 4)(torch.ones(2, 5))",
        "nn.Linear(3, 4)(torch.ones(()))", "nn.Linear(3, 4).forward(torch.ones(2, 3))",
        "nn.Linear(3, 4, dtype=torch.float64)(torch.ones(2, 3, dtype=torch.float64))",
        "nn.Linear(3, 4, dtype=torch.float64)(torch.ones(2, 3))",
        "nn.Linear(3, 4).weight", "nn.Linear(3, 4).bias", "nn.Linear(3, 4, bias=False).bias",
        "nn.Linear(0, 4)(torch.ones(2, 0))", "nn.Linear(-1, 4)", "nn.ReLU()(torch.ones(2, 3))",
        "nn.Dropout(0.5)(torch.ones(2, 3))", "nn.Tanh()(torch.ones(2, 3, dtype=torch.float64))",
        "nn.Identity()(torch.ones(2, 3))", "nn.Sigmoid()(torch.ones(2, 3, dtype=torch.int64))",
        "nn.Conv2d(3, 8, 3)(torch.ones(1, 3, 8, 8))",
        "nn.Conv2d(3, 8, 3, stride=2, padding=1)(torch.ones(2, 3, 8, 8))",
        "nn.Conv2d(3, 8, 3, padding='same')(torch.ones(2, 3, 8, 8))",
        "nn.Conv2d(3, 8, 3)(torch.ones(2, 4, 8, 8))",
        "nn.Conv2d(3, 8, 5)(torch.ones(2, 3, 3, 3))",
        "nn.Conv2d(6, 12, 3, groups=2).weight",
        "nn.Conv1d(3, 8, 3)(torch.ones(2, 3, 10))",
        "nn.Conv3d(3, 8, 3)(torch.ones(1, 3, 5, 6, 7))",
        "nn.MaxPool1d(2)(torch.ones(2, 3, 8))",
        "nn.MaxPool2d(2)(torch.ones(2, 3, 8, 9))",
        "nn.MaxPool2d(2, ceil_mode=True)(torch.ones(2, 3, 9, 9))",
        "nn.AvgPool2d(2)(torch.ones(2, 3, 8, 8))",
        "nn.AdaptiveAvgPool2d((4, 5))(torch.ones(2, 8, 7, 7))",
        "nn.AdaptiveAvgPool2d((None, 5))(torch.ones(2, 8, 7, 7))",
        "nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))(torch.ones(3, 4))",
        "nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(5, 2))(torch.ones(3, 4))",
        "nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), "
        "nn.Flatten(), nn.Linear(256, 10))(torch.ones(4, 3, 8, 8))",
        "nn.Embedding(10, 4)(torch.tensor([1, 2]))", "nn.Embedding(10, 4)(torch.tensor(1))",
        "nn.Embedding(10, 4)(torch.ones(2))", "nn.Embedding(10, 4).weight",
        "nn.LayerNorm(4)(torch.ones(2, 4))", "nn.LayerNorm(4)(torch.ones(2, 5))",
        "nn.LayerNorm((3, 4))(torch.ones(2, 3, 4))", "nn.LayerNorm((3, 4))(torch.ones(4))",
        "nn.Flatten()(torch.ones(2, 3, 4))", "nn.Flatten(0, 1)(torch.ones(2, 3, 4))",
        "nn.Flatten()(torch.ones(3))",
        "nn.BatchNorm1d(3)(torch.ones(2, 3))", "nn.BatchNorm1d(3)(torch.ones(2, 3, 4))",
        "nn.BatchNorm1d(3)(torch.ones(3))", "nn.BatchNorm1d(3)(torch.ones(2, 4))",
        "nn.BatchNorm2d(3)(torch.ones(2, 3, 4, 5))", "nn.BatchNorm2d(3)(torch.ones(2, 3, 4))",
        "nn.BatchNorm3d(3)(torch.ones(2, 3, 2, 2, 2))",
        "nn.GroupNorm(2, 6)(torch.ones(2, 6, 4, 4))", "nn.GroupNorm(2, 6)(torch.ones(2, 4, 4, 4))",
        "nn.GroupNorm(4, 6)",
        "nn.Softmax(dim=-1)(torch.ones(2, 3))", "nn.Softmax(dim=2)(torch.ones(2, 3))",
        "nn.LogSoftmax(dim=1)(torch.ones(2, 3))",
        "torch.ones(2, 3).numpy()", "torch.ones(2, 3).numpy().sum(axis=0)", "torch.ones(2, 3).detach().numpy().T",
        "torch.einsum('ij,jk->ik', torch.ones(2, 3), torch.ones(3, 4))",
        "torch.einsum('ij,jk->ik', torch.ones(2, 3), torch.ones(4, 4))",
        "torch.einsum('ij,jk', torch.ones(2, 3), torch.ones(3, 4, dtype=torch.float64))",
        "torch.tensordot(torch.ones(2, 3), torch.ones(3, 4), dims=1)",
        "torch.ones(2, 3).new_ones(4)", "torch.ones(2, 3).new_tensor([1, 2])", "torch.zeros(2, 3).bernoulli()",
        # `clamp` with tensor bounds: a bound of no axes widens only into a higher kind.
        "torch.clamp(torch.ones((), dtype=torch.bool), torch.ones((), dtype=torch.int64), "
        "torch.ones((2, 3), dtype=torch.uint8))",
        "torch.clamp(torch.ones((2, 3), dtype=torch.int32), torch.ones((), dtype=torch.float64))",
        "torch.clamp(torch.ones(2, 3), torch.ones((), dtype=torch.float64), torch.ones((), dtype=torch.float64))",
        "torch.ones((2, 3), dtype=torch.uint8).clamp(torch.ones((), dtype=torch.int64), torch.ones(3))",
        "torch.ones((), dtype=torch.int8).clamp(max=torch.ones((2, 3), dtype=torch.int64))",
        "torch.ones(2, 3).clamp(torch.ones(4))", "torch.ones((2, 3), dtype=torch.int64).clamp(0.5, 1.5)",
        # `cat` and `hstack` leave out a tensor of shape (0,).
        "torch.cat([torch.empty(0), torch.ones(4, 3)])", "torch.cat([torch.ones(4, 3), torch.empty(0)], dim=1)",
        "torch.cat([torch.empty(0), torch.ones(4, 3), torch.ones(4, 3)], dim=-1)",
        "torch.cat([torch.empty(0), torch.ones(4, 3)], dim=5)", "torch.cat([torch.empty(0), torch.empty(0)])",
        "torch.cat([torch.empty(0), torch.empty(0)], 1)", "torch.cat([torch.empty(0), torch.ones(3)])",
        "torch.cat([torch.empty(0), torch.ones(3)], 1)", "torch.cat([torch.ones(4, 3), torch.ones(3)])",
        "torch.cat([torch.ones(0, 3), torch.ones(4, 3)])", "torch.cat([torch.ones(0, 5), torch.ones(4, 3)])",
        "torch.cat([torch.empty(0), torch.ones(4, 3), torch.ones(4, 5)])",
        "torch.cat([torch.empty(0), torch.ones(4, 3, dtype=torch.int32)])",
        "torch.hstack([torch.empty(0), torch.ones(4, 3)])", "torch.hstack([torch.ones(4, 3), torch.empty(0)])",
        "torch.hstack([torch.empty(0), torch.ones(3)])", "torch.hstack([torch.empty(0), torch.empty(0)])",
        "torch.hstack([torch.ones(4, 3), torch.ones(3)])", "torch.vstack([torch.empty(0), torch.ones(4, 3)])",
        "torch.stack([torch.empty(0), torch.ones(4, 3)])",
        # `masked_fill` broadcasts the tensor with the mask.
        "torch.ones(3).masked_fill(torch.ones(4, 3) > 0, 0)",
        "torch.masked_fill(torch.ones(4, 3), torch.ones(3) > 0, 0)",
        "torch.ones(4, 4).masked_fill(torch.ones(2, 4, 4) > 0, 0.0)",
        "torch.ones(4, 3).masked_fill(torch.ones(4, dtype=torch.bool), 0)",
        "torch.ones(4, 3).masked_fill(mask=torch.ones(4, 3) > 0, value=0.0)",
        "torch.ones(4, 3).masked_fill_(torch.ones(3) > 0, 0)", "torch.ones(3).masked_fill_(torch.ones(4, 3) > 0, 0)",
        # The shape of the other tensor, where the tensor can take it.
        "torch.ones(4, 3).expand_as(torch.ones(3))", "torch.ones(4, 3).expand_as(torch.ones(4, 1))",
        "torch.ones(4, 1).expand_as(torch.ones(4, 3))", "torch.ones(()).expand_as(torch.ones(4, 3))",
        "torch.ones(4, 3).expand_as(torch.ones(2, 4, 3))", "torch.ones(4, 3).view_as(torch.ones(2, 6))",
        "torch.ones(4, 3).view_as(torch.ones(2, 5))", "torch.ones(4, 3).reshape_as(torch.ones(12))",
        "torch.ones(4, 3).reshape_as(torch.ones(5))",
        # One shift for each dim.
        "torch.roll(torch.ones(4, 3), (1, 2))", "torch.roll(torch.ones(4, 3), 1, (0, 1))",
        "torch.roll(torch.ones(4, 3), (1, 2), 0)", "torch.roll(torch.ones(4, 3), (1,), 0)",
        "torch.roll(torch.ones(4, 3), 1, (0,))", "torch.roll(torch.ones(4, 3), (1, 2), (0, 0))",
        "torch.roll(torch.ones(4, 3), (1,))", "torch.roll(torch.ones(4, 3), [1, 2], [0])",
        "torch.ones(4, 3).roll((1, 2, 3), (0, 1))", "torch.ones(4, 3).roll(1)",
    ):
        cases.append((expr, "library"))
    return cases


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", default="1-3")
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--workdir", default=".torch-differential")
    parser.add_argument("--families", action="store_true", help="print agree/unclaimed per family")
    parser.add_argument("--unclaimed", action="store_true", help="print each expression numty claims nothing for")
    parser.add_argument("--library", action="store_true", help="check library_cases() in place of the seeds")
    args = parser.parse_args(argv)
    if args.library:
        report = check(library_cases(), Path(args.workdir) / "library")
        for finding in report.findings:
            print(f"[library] [{finding.family}] {finding}")
        if args.unclaimed:
            for line in report.unclaimed:
                print(f"[library] UNCLAIMED {line}")
        print(f"library: {len(report.findings)} findings; "
              f"{ {k: v for k, v in report.counts.items() if ': ' not in k} }")
        return 1 if report.findings else 0
    first, _, last = args.seeds.partition("-")
    seeds = range(int(first), int(last or first) + 1)
    total: Counter[str] = Counter()
    bad = 0
    for seed in seeds:
        report = check(torch_cases(seed, args.count), Path(args.workdir) / f"seed{seed}")
        total.update(report.counts)
        if args.unclaimed:
            for line in report.unclaimed:
                print(f"[seed {seed}] UNCLAIMED {line}")
        for finding in report.findings:
            bad += 1
            print(f"[seed {seed}] [{finding.family}] {finding}")
    summary = {k: v for k, v in total.items() if ": " not in k}
    print(f"seeds {args.seeds}: {bad} findings; {dict(summary)}")
    if args.families:
        families = sorted({k.split(": ", 1)[1] for k in total if ": " in k and not k.startswith("fn ")})
        for family in families:
            print(f"  {family}: agree {total[f'agree: {family}']}, unclaimed {total[f'unclaimed: {family}']}")
        functions = sorted({k.split(": ", 1)[1] for k in total if k.startswith("fn ")})
        for function in functions:
            print(f"  fn {function}: agree {total[f'fn agree: {function}']}, "
                  f"unclaimed {total[f'fn unclaimed: {function}']}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

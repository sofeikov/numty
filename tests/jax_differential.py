"""Differential oracle for JAX: numty's static answer against what JAX returns.

The NumPy oracle (tests/differential.py) generates NumPy expressions.
`jax.numpy` keeps NumPy's names, so each concrete expression is also a
JAX expression once `np.` is read as `jnp.`. This module asks mypy+numty
for the type of that text and evaluates it with JAX. The two must agree:

- a shape or dtype numty claims must be the one JAX produces;
- an expression JAX rejects for its shapes must not get a fully
  concrete type with no diagnostic;
- an expression JAX accepts must not draw a numty shape error.

An expression JAX has no function for, or one that is not a call the
plugin solves, keeps the type of JAX's stubs (`jax.Array`), which claims
nothing; it is counted as unclaimed, not failed.

Used by tests/test_jax.py; run it by hand for a longer hunt:

    PYTHONPATH=. python -m tests.jax_differential --seeds 1-20 --count 400
"""

from __future__ import annotations

import argparse
import re
import sys
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from tests.differential import (
    _ASSERTING_CODES, INTERNAL_MARK, Node, _eval_dim, dtype_names, generate, parse_type, run_mypy,
)

_SHAPE_ERRORS = (ValueError, IndexError, TypeError)

# Text JAX has no reading of: NumPy-only modules and arguments, in-place
# writes, and functions whose JAX twin takes other arguments.
_NOT_JAX = re.compile(
    r"np\.(lib\.|random\.|ma\.|char\.|strings\.|rec\.|emath\.|matlib\.|polynomial\.|datetime64|timedelta64"
    r"|longdouble|clongdouble|object_|str_|bytes_|void|intp|uintp|errstate|nditer|ndindex|fromiter|frombuffer"
    r"|putmask|put\(|copyto|place|fill_diagonal|put_along_axis|require|asfortranarray|ascontiguousarray"
    r"|asanyarray|float128|complex256|dtype\()"
    r"|out=|order=|subok=|like=|casting=|\.flat\b|\.fill\(|\.sort\(|\.partition\(|\.resize\(|\.put\(|\.itemset\("
    r"|\.setfield\(|\.byteswap\(|\.newbyteorder\(|\.tolist\(|\.tobytes\(|\.item\("
    r"|\"datetime64|\"timedelta64|\"M8|\"m8|\"O\"|\"U\d*\"|\"S\d*\"|dtype=object|dtype=str|dtype=bytes"
)


def to_jax(expr: str) -> str | None:
    """A generated NumPy expression as JAX text, None when it has no JAX reading."""
    if _NOT_JAX.search(expr):
        return None
    return re.sub(r"\bnp\.", "jnp.", expr)


@dataclass
class Claim:
    """What a revealed `numty.jax.Array` asserts. None means "not claimed"."""

    dims: list[int | None] | None
    dtypes: set[str] | None

    @property
    def concrete(self) -> bool:
        return self.dims is not None and all(d is not None for d in self.dims)


def claim_of(node: Node) -> Claim | None:
    if node.name != "numty.jax.Array" or len(node.args) != 2:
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


@dataclass
class Finding:
    kind: str
    expr: str
    static: str
    runtime: str
    family: str = ""

    def __str__(self) -> str:
        return f"{self.kind}: {self.expr}\n    numty: {self.static}\n    jax:   {self.runtime}"


def _describe(value: object) -> str:
    import jax

    if isinstance(value, BaseException):
        return f"raises {type(value).__name__}: {str(value)[:120]}"
    if isinstance(value, jax.Array):
        return f"shape {tuple(value.shape)}, dtype {value.dtype}"
    if isinstance(value, (tuple, list)):
        return f"{type(value).__name__} of " + ", ".join(_describe(v) for v in value[:4])
    return type(value).__name__


def evaluate(expr: str) -> object:
    import jax
    import jax.numpy as jnp
    import numpy as np

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return eval(expr, {"jax": jax, "jnp": jnp, "np": np})
        except Exception as exc:  # the exception is the answer
            return exc


def _compare(node: Node, value: object) -> str | None:
    import jax

    claim = claim_of(node)
    if claim is not None:
        if not isinstance(value, jax.Array):
            return "WRONG_KIND"
        shape = tuple(value.shape)
        if claim.dims is not None and (
            len(claim.dims) != len(shape) or any(d is not None and d != s for d, s in zip(claim.dims, shape))
        ):
            return "WRONG_SHAPE"
        if claim.dtypes is not None and str(value.dtype) not in claim.dtypes:
            return "WRONG_DTYPE"
        return None
    if node.name == "numpy.ndarray" and isinstance(value, jax.Array):
        return "WRONG_KIND"
    if isinstance(value, (tuple, list)) and value and all(isinstance(v, jax.Array) for v in value):
        if node.name in ("tuple", "builtins.tuple") and len(node.args) == len(value):
            if not any(a.name == "..." for a in node.args):
                for sub, item in zip(node.args, value):
                    bad = _compare(sub, item)
                    if bad:
                        return bad
        elif node.name in ("list", "builtins.list") and len(node.args) == 1:
            for item in value:
                bad = _compare(node.args[0], item)
                if bad:
                    return bad
    return None


def _claims_concrete(node: Node) -> bool:
    claim = claim_of(node)
    if claim is not None:
        return claim.concrete
    return bool(node.args) and node.name in ("tuple", "builtins.tuple", "list", "builtins.list") and all(
        _claims_concrete(a) for a in node.args
    )


@dataclass
class Report:
    findings: list[Finding]
    counts: Counter[str]
    raw: str
    unclaimed: list[str]


def render(exprs: list[str]) -> tuple[str, list[int]]:
    out = ["import jax", "import jax.numpy as jnp", "import numpy as np"]
    lines: list[int] = []
    for expr in exprs:
        out.append(f"reveal_type({expr})")
        lines.append(len(out))
    return "\n".join(out) + "\n", lines


def check(exprs: list[tuple[str, str]], workdir: Path) -> Report:
    """Compare numty's answer with JAX's for each (expression, family)."""
    source, lines = render([expr for expr, _ in exprs])
    reveals, errors, raw = run_mypy(source, workdir)
    findings: list[Finding] = []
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
        if isinstance(value, BaseException) and not isinstance(value, _SHAPE_ERRORS):
            counts["not jax"] += 1  # no such function, not implemented, a tracer error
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
            unclaimed.append(f"[{family}] {expr}  ->  {revealed}  (jax: {_describe(value)})")
    return Report(findings, counts, raw, unclaimed)


_CALLEE = re.compile(r"^(?:jnp\.((?:linalg\.|fft\.)?\w+)\(|.*?\)\.(\w+)\()")


def callee(expr: str) -> str:
    """The function or method an expression calls first, for the per-function table."""
    found = _CALLEE.match(expr)
    if found is None:
        return "(operator)"
    return found[1] or "." + found[2]


def jax_cases(seed: int, count: int) -> list[tuple[str, str]]:
    """(JAX expression, family) for the concrete cases of one seed that have a JAX reading."""
    cases: list[tuple[str, str]] = []
    for case in generate(seed, count, symbolic=False):
        text = to_jax(case.expr)
        if text is not None:
            cases.append((text, case.family))
    return cases


_LIBRARY_DTYPES = ("float32", "float16", "float64", "int32", "int8", "uint8", "bool_", "complex64")
_LIBRARY_SHAPES = ("(3, 4)", "(5,)", "()", "(2, 0, 3)")


def library_cases() -> list[tuple[str, str]]:
    """The calls the generator of NumPy expressions cannot write.

    `jax.nn` and `jax.random` have no NumPy twin, the functions of
    `jnp.linalg` are under `jax.jit`, and the rest are calls JAX takes
    otherwise than NumPy that an earlier run of this oracle found.
    """
    from numty_plugin._jax import JAX_NN, JAX_RANDOM

    cases: list[tuple[str, str]] = []
    for name in sorted(JAX_NN):
        for dtype in _LIBRARY_DTYPES:
            for shape in _LIBRARY_SHAPES:
                cases.append((f"jax.nn.{name}(jnp.ones({shape}, dtype=jnp.{dtype}))", "nn"))
    key = "jax.random.key(0)"
    for name in sorted(JAX_RANDOM):
        for shape in _LIBRARY_SHAPES:
            cases.append((f"jax.random.{name}({key}, {shape})", "random"))
            cases.append((f"jax.random.{name}({key}, {shape}, jnp.float16)", "random"))
            cases.append((f"jax.random.{name}({key}, shape={shape}, dtype=jnp.float64)", "random"))
            cases.append((f"jax.random.{name}({key}, {shape}, dtype=jnp.int32)", "random"))
        cases.append((f"jax.random.{name}({key})", "random"))
    for dtype in _LIBRARY_DTYPES:
        square = f"jnp.ones((3, 3), dtype=jnp.{dtype})"
        wide = f"jnp.ones((2, 4, 3), dtype=jnp.{dtype})"
        vector = f"jnp.ones((3,), dtype=jnp.{dtype})"
        for expr in (
            f"jnp.linalg.inv({square})", f"jnp.linalg.det({square})", f"jnp.linalg.solve({square}, {vector})",
            f"jnp.linalg.solve({square}, jnp.ones((4,)))", f"jnp.linalg.inv({wide})", f"jnp.linalg.norm({wide})",
            f"jnp.linalg.norm({wide}, axis=-1)", f"jnp.linalg.cholesky({square})", f"jnp.linalg.eigh({square})",
            f"jnp.linalg.qr({wide})", f"jnp.linalg.svd({wide})", f"jnp.linalg.slogdet({square})",
            f"jnp.linalg.matrix_power({square}, 2)", f"jnp.linalg.pinv({wide})", f"jnp.linalg.eigvalsh({square})",
            f"abs({wide})", f"-{vector}", f"~{vector}", f"{vector} ** 2", f"2 ** {vector}", f"{vector} ** {vector}",
            f"jnp.power({vector}, 2)", f"divmod({vector}, 2)", f"{vector}.round(1)", f"jnp.round({vector})",
            f"{wide}.argmax(axis=1)", f"jnp.argmin({wide}, axis=0)", f"jnp.sort({vector})", f"{wide}.argsort()",
            f"jnp.cov({wide}[0])", f"jnp.corrcoef({wide}[0])", f"jnp.clip({wide}, 0, 1)", f"jnp.tril({vector})",
            f"jnp.cumsum(jnp.ones((), dtype=jnp.{dtype}), axis=0)", f"jnp.zeros((), dtype=jnp.{dtype}).argsort()",
            f"jnp.fft.fft({vector})", f"jnp.fft.rfft({wide})", f"jnp.fft.irfft({wide})", f"jnp.fft.ifft2({wide})",
            f"{wide}[[0, 1]]", f"{wide}[jnp.array([0, 1])]", f"{wide}[0, :, 5]", f"{wide}.at[0].set(1)",
            f"{wide}.at[0].divide(2)", f"jnp.gradient({wide}, axis=(0, 1))[1]",
            f"{wide}.T", f"{wide}.mT", f"{wide}.real", f"{wide}.imag", f"{wide}.conj()", f"{wide}.copy()",
            f"{wide} @ {vector}", f"{vector} @ {wide}", f"{wide} + np.ones((4, 3))", f"{wide} * 2.5", f"{wide} + 1j",
            f"jnp.where({wide} > 0, {wide}, 0)", f"jnp.einsum('bij,j->bi', {wide}, {vector})",
            f"jnp.einsum('ii', {square})", f"jnp.asarray(np.ones((2, 2), dtype=np.{dtype}))",
            f"jnp.arange(4, dtype=jnp.{dtype})", f"jnp.full((2, 2), 1, dtype=jnp.{dtype})",
            f"jnp.convolve({vector}, {vector})", f"jnp.correlate({vector}, {vector})",
            f"jnp.convolve({vector}, jnp.ones((2,), dtype=jnp.float16))", f"jnp.cross({vector}, {vector})",
            f"jnp.linalg.cross({vector}, {vector})", f"jnp.cross({vector}, jnp.ones((3,), dtype=jnp.int32))",
            f"jnp.angle({wide})", f"jnp.gradient({wide}, axis=1)", f"{wide}[..., [0, 3]]", f"{wide}[0, [1, 9]]",
            f"jnp.sinc({wide})", f"jnp.i0({wide})", f"jnp.trapezoid({wide})", f"jnp.trapezoid({wide}, dx=0.5)",
            f"jnp.trapezoid({wide}, jnp.ones((3,), dtype=jnp.float16))", f"jnp.interp({wide}, {vector}, {vector})",
            f"jnp.interp({vector}, jnp.ones((3,), dtype=jnp.float16), {vector})", f"{vector} - {vector}",
            f"jnp.cumulative_sum({wide}, axis=0)", f"jnp.cumulative_sum({vector}, include_initial=True)",
            f"jnp.cumulative_sum({vector}, dtype=jnp.int8)", f"jnp.cumulative_prod({vector})",
            f"jnp.sum({wide}, promote_integers=False)", f"jnp.prod({wide}, 0, promote_integers=False)",
            f"{wide}.sum(1, promote_integers=False)", f"{wide}.sum(promote_integers=False, dtype=jnp.int16)",
            f"jnp.argsort({wide}, axis=1, dtype=jnp.int16)", f"jnp.argsort({wide}, dtype=None)",
            f"jnp.matmul({wide}, {vector}, preferred_element_type=jnp.float32)",
            f"jnp.matmul({wide}, {square}, preferred_element_type=None)",
            f"jnp.dot({square}, {square}, preferred_element_type=jnp.float32)",
            f"jnp.inner({square}, {vector}, preferred_element_type=jnp.float32)",
            f"jnp.vdot({vector}, {vector}, preferred_element_type=jnp.float32)",
            f"jnp.vecdot({square}, {vector}, preferred_element_type=jnp.float32)",
            f"jnp.tensordot({wide}, {square}, 1, preferred_element_type=jnp.float32)",
            f"jnp.einsum('ij,jk->ik', {square}, {square}, preferred_element_type=jnp.float32)",
            f"jnp.convolve({vector}, {vector}, preferred_element_type=jnp.float32)",
            f"jnp.correlate({vector}, {vector}, preferred_element_type=jnp.float32)",
            # Arrays JAX types weakly: they give way to the dtype of the other one.
            f"{vector} * jnp.where({vector} > 0, 1.0, 0.0)", f"jnp.where({vector} > 0, 1, 0) + {vector}",
            f"jnp.asarray(2.0) * {vector}", f"jnp.full((3,), 2) + {vector}", f"{vector} / jnp.sqrt(2.0)",
            f"jnp.maximum(-jnp.full((1,), 0.5), {vector})", f"({vector} + 1.5) * jnp.ones((3,), dtype=jnp.float16)",
            f"({vector} * 2) * jnp.ones((3,), dtype=jnp.int8)", f"jnp.stack([jnp.full((3,), 0.5), {vector}])",
            f"jnp.dot(jnp.full((3,), 0.5), {vector})", f"{vector} * jnp.array([1.0, 2.0, 3.0])",
            f"jnp.clip({vector}, 0.5, 1.5) * jnp.ones((3,), dtype=jnp.float16)",
            f"jnp.full((3, 3), 0.5)[0] * {vector}", f"jnp.full((3,), {vector}[0]) * {vector}",
        ):
            cases.append((expr, "library"))
    for expr in (
        "jnp.arange(5)", "jnp.arange(0.0, 1.0, 0.25)", "jnp.arange(2, 10, 3)", "jnp.linspace(0, 1, 7)",
        "jnp.full((2, 3), 7)", "jnp.full((2, 3), 7.0)", "jnp.full((2,), True)", "jnp.array([1, 2, 3])",
        "jnp.array([[1.0, 2.0], [3.0, 4.0]])", "jnp.array(3)", "jnp.array(2.5)", "jnp.asarray([True, False])",
        "jnp.eye(3)", "jnp.eye(2, 5, dtype=jnp.int32)", "jnp.zeros(4)", "jnp.zeros((2, 3), jnp.int64)",
        "jnp.ones((2, 3)).sum()", "jnp.ones((2, 3)).mean(axis=0)", "jnp.ones((2, 3), jnp.int32).mean()",
        "jnp.ones((2, 3), jnp.int8).sum()", "jnp.ones((2, 3), bool).sum(axis=1)", "jnp.ones((2, 3)).shape",
        "jnp.ones((2, 3)).size", "jnp.ones((2, 3)).ndim", "len(jnp.ones((2, 3)))", "jnp.ones((2, 3)) @ jnp.ones((2,))",
        "jnp.ones((2, 3)) + jnp.ones((4,))", "jnp.concatenate([jnp.ones((2, 3)), jnp.ones((2, 4))])",
        "jnp.ones((2, 3)).reshape(4, 2)", "jnp.ones((2, 3)).reshape(-1)", "jnp.stack([jnp.ones(3), jnp.ones(3)])",
        "jnp.float32(2) * jnp.ones((3,))", "jnp.ones((3,)) // 2", "jnp.ones((3,)) > 0", "jnp.ones((3,), jnp.int32) / 2",
        "jnp.ones((3,), jnp.int32) + 1.5", "jnp.ones((3,), jnp.int8) + jnp.ones((3,), jnp.uint8)",
        "jnp.ones((3,), jnp.int32) + jnp.ones((3,), jnp.uint32)",
        "jnp.ones((3,), jnp.float16) + jnp.ones((3,), jnp.int32)",
        # `start` by keyword, and the length `total_repeat_length` gives.
        "jnp.arange(start=1, stop=5)", "jnp.arange(stop=5, start=1, step=2)", "jnp.arange(start=0.5, stop=3)",
        "jnp.arange(1, stop=5)", "jnp.arange(stop=5)", "jnp.repeat(jnp.ones((4, 3)), 2, axis=0, total_repeat_length=5)",
        "jnp.repeat(jnp.ones((4, 3)), 2, total_repeat_length=9)",
        "jnp.repeat(jnp.ones((4, 3)), jnp.array([1, 2, 0, 1]), axis=0, total_repeat_length=5)",
        "jnp.repeat(jnp.ones((4, 3)), 2, axis=1, total_repeat_length=None)",
        "jnp.repeat(jnp.ones((4, 3)), 2, axis=2, total_repeat_length=5)",
        "jnp.ones((4, 3)).repeat(2, 0, total_repeat_length=3)",
        "jnp.vsplit(jnp.ones(3), 3)", "jnp.vsplit(jnp.ones(3), [1])", "jnp.vsplit(jnp.ones(3), 2)",
        "jnp.vsplit(jnp.ones(()), 1)", "jnp.vsplit(jnp.ones((4, 3)), 2)",
        "jnp.roll(jnp.ones((4, 3)), 1, (0, 1))", "jnp.roll(jnp.ones((4, 3)), (1, 2), 0)",
        "jnp.roll(jnp.ones((4, 3)), (1, 2, 3), (0, 1))",
        "jnp.concatenate([jnp.ones(0), jnp.ones((4, 3))])", "jnp.hstack([jnp.ones(0), jnp.ones((4, 3))])",
    ):
        cases.append((expr, "library"))
    return cases


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", default="1-3")
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--workdir", default=".jax-differential")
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
        report = check(jax_cases(seed, args.count), Path(args.workdir) / f"seed{seed}")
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

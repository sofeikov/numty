"""numty_infer follows what each name holds, and uses the sizes that annotations state (issues 605 and 607).

Every expected answer is also checked against NumPy: the function runs for a
range of sizes, and the array it returns must have the inferred shape.
"""
from __future__ import annotations

import ast
import itertools
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from numty_infer import infer_repo, infer_source
from numty_infer._bindings import bound_names, nonlocal_names, value_bindings
from numty_infer._guards import guard_for_source
from tests.test_static import run_mypy

_HEADER = "import numpy as np\nfrom contextlib import nullcontext\nfrom numty import F64\n\n"
_CALLEES = """
def swap(p, q):
    p, q = q, p
    return p

def halves(p):
    first, *rest = (p.T, 1)
    n = first.shape[0]
    return first.reshape(n, -1)

"""
_AB = 'a: F64["N K"], b: F64["K M"]'
_X = 'x: F64["N K"]'


def _source(params: str, body: str) -> str:
    return f"{_HEADER}{_CALLEES}def f({params}):\n" + "".join(f"    {line}\n" for line in body.split("\n"))


def _returned(src: str) -> tuple[str, ...] | None:
    found = next((fn for fn in infer_source(src, default_dtype="F64").functions if fn.name == "f"), None)
    return None if found is None or found.returns is None else found.returns.dims


def _value(size: str, sizes: dict[str, int]) -> int:
    return max(eval(size, {}, sizes), 0)


def _runs(src: str, params: str) -> list[tuple[dict[str, int], Any]]:
    """What the function returns for each choice of sizes that it takes, None for an exception about shapes."""
    scope: dict[str, Any] = {}
    exec(src, scope)
    shapes = [spec.split() for spec in re.findall(r'F64\["([^"]*)"\]', params)]
    names = sorted({name for shape in shapes for size in shape for name in re.findall(r"[A-Z]", size)})
    out = []
    for values in itertools.product((1, 2, 3, 4), repeat=len(names)):
        sizes = dict(zip(names, values))
        arrays = [np.ones([_value(size, sizes) if size != "int" else 3 for size in shape]) for shape in shapes]
        try:
            out.append((sizes, scope["f"](*arrays)))
        except (AssertionError, ValueError, IndexError):
            out.append((sizes, None))
    return out


_NAMES = [
    # The value of a starred assignment, and of every other form of unpacking.
    (_AB, "a, b, *rest = (b.T, a.T, 1)\nreturn a @ b", ("M", "N")),
    (_AB, "*rest, a, b = [1, b.T, a.T]\nreturn a @ b", ("M", "N")),
    (_AB, "a, b = b.T, a.T\nreturn a @ b", ("M", "N")),
    (_AB, "[a, (b, c)] = b.T, (a.T, 2)\nreturn a @ b", ("M", "N")),
    (_AB, "a, *rest = dict(p=b)['p'].T, 1\nreturn a", None),
    (_AB, "a, *rest = (b.T, a.T)\nreturn rest", None),
    (_X, "x = y = x.T\nreturn y", ("K", "N")),
    (_AB, "return swap(a, b)", ("K", "M")),
    (_X, "return halves(x)", ("K", "N")),
    # A name can have another value after a block, `:=`, `del` or a call of a nested function.
    (_X, "if len(x) > 2:\n    x = x.T\nreturn x", None),
    (_X, "for x in [x.T]:\n    pass\nreturn x", None),
    (_X, "with nullcontext(x.T) as x:\n    pass\nreturn x", None),
    (_X, "y = (x := x.T) * 2\nreturn x", None),
    (_X, "def go():\n    nonlocal x\n    x = x.T\ngo()\nreturn x", None),
    (_X, "try:\n    x = x.T\nfinally:\n    pass\nreturn x", None),
    (_X, "x.shape = (-1,)\nreturn x", None),
    (_X, "del x\nx = np.zeros(3)\nreturn x", ("3",)),
    # Such a name is not a number: `x + z` can have more axes than `x`.
    (_X, "if len(x) > 2:\n    z = x[None]\nelse:\n    z = x[None]\nreturn x + z", None),
    (_X, "if len(x) > 2:\n    z = x[None]\nelse:\n    z = x[None]\ny = z\nreturn x + y", None),
    (_X, "eps = 1.0\nif len(x) > 2:\n    eps = 2.0\nreturn x + eps", ("N", "K")),
    # A return inside a block gives another shape.
    (_X, "if len(x) > 2:\n    return x.T\nreturn x", None),
    # Sizes follow the array that the name holds now.
    (_X, "x = x.T\nreturn x.reshape(x.shape[0], -1)", ("K", "N")),
    (_X, "x = x * 2\nn, k = x.shape\nreturn x.reshape(k, n)", ("K", "N")),
    (_X, "x = x.T\nn, *rest = x.shape\nreturn np.zeros(n)", ("K",)),
    (_X, "*rest, k = x.shape\nreturn np.zeros(k)", ("K",)),
    (_X, "n, k = x.shape\nn, k = k, n\nreturn x.reshape(n, k)", ("K", "N")),
    (_X, "n = x.shape[0]\nn *= 2\nreturn np.zeros(n)", None),
    (_X, "n = x.shape[0]\nn = int(x.sum())\nreturn np.zeros(n)", None),
    (_X, "n = x\nn = x.shape[0]\nreturn np.zeros(n)", ("N",)),
]

_SIZES = [
    # `a + b` has size N, except when N is 1.
    ('a: F64["N"], b: F64["M"]', "return a + b", None),
    ('a: F64["N"], b: F64["M"]', "return np.add(a, b)", None),
    ('x: F64["N K"]', "return x / x.sum(axis=1)", None),
    ('a: F64["N"], b: F64["N"]', "return a + b", ("N",)),
    ('a: F64["N"], b: F64["1"]', "return a + b", ("N",)),
    ('a: F64["N"], b: F64["M"]', "assert a.shape == b.shape\nreturn a + b", ("N",)),
    ('a: F64["N"], b: F64["M"]', "if a.shape[0] != b.shape[0]:\n    raise ValueError\nreturn a + b", ("N",)),
    ('a: F64["N K"], b: F64["J M"]', "return a @ b", ("N", "M")),
    # The return has the sizes the parameters are annotated with.
    ('x: F64["N 4"]', "return x * 2", ("N", "4")),
    ('x: F64["N N+1"]', "return x.T", ("N+1", "N")),
    ('x: F64["N int"]', "return x.T", ("int", "N")),
    ('x: F64["N K"], y: F64["N J"]', "return np.outer(x[:, 0], y[:, 0])", ("N", "N")),
    ('x: F64["N K"], y: F64["N J"]', "return np.concatenate([x[:, 0], y[:, 0]])", ("2*N",)),
    ('x: F64["N"]', "return x[1:]", ("N-1",)),
]


@pytest.mark.parametrize("params, body, expected", [*_NAMES, *_SIZES])
def test_return_shape(params: str, body: str, expected: tuple[str, ...] | None) -> None:
    src = _source(params, body)
    assert _returned(src) == expected
    returned = [(sizes, out) for sizes, out in _runs(src, params) if out is not None]
    assert returned
    for sizes, out in returned:
        if expected is not None:
            assert out.ndim == len(expected)
            assert all(size == "int" or _value(size, sizes) == n for size, n in zip(expected, out.shape)), sizes


def test_a_parameter_gets_the_size_that_the_other_one_states() -> None:
    src = _source('x: F64["N 4"], y', "assert y.ndim == 2\nassert x.shape == y.shape\nreturn x + y")
    assert 'def f(x: F64["N 4"], y: F64["N 4"]) -> F64["N 4"]:' in infer_source(src, default_dtype="F64").source_out


_AXES = 'x: F64["N K"], y: F64["J M"]'
_GUARDS = [
    ("with nullcontext():\n    x = x.T\nreturn x @ y", "N == J"),
    ("n, k = x.shape\nn, k = k, n\nreturn x.reshape(n, k) @ y", "N == J"),
    ("x, *rest = (x.T, 1)\nreturn x @ y", "N == J"),
    ("x = x.T\nreturn np.zeros((3, x.shape[0])) @ y", "K == J"),
    ("for x in [x.T]:\n    pass\nreturn x @ y", None),
    ("z = (x := x.T) * 2\nreturn x @ y", None),
    ("def go():\n    nonlocal x\n    x = x.T\ngo()\nreturn x @ y", None),
    ("if len(x) > 2:\n    x = x.T\nelse:\n    raise TypeError\nreturn x @ y", None),
    ("if len(x) > 2:\n    x = x.T\nz = x\nreturn z @ y", None),
    # `flag` is not a test of sizes: what the branch needs is not needed by each call.
    ("if flag:\n    x = x + y\nreturn x", None),
    ("with nullcontext(x @ y):\n    pass\nreturn x", None),
]


@pytest.mark.parametrize("body, expected", _GUARDS)
def test_guard_is_about_the_array_a_name_holds(body: str, expected: str | None) -> None:
    """A guard on the wrong size raises for calls that are right."""
    src = _source(f"{_AXES}, flag: bool = False", body)
    guard = guard_for_source(src, "f")
    assert guard is not None
    assert guard.complete == (expected is not None)
    if expected is None:
        return
    assert str(guard.guard) in (expected, " == ".join(reversed(expected.split(" == "))))
    for sizes, out in _runs(src, _AXES):
        assert (out is not None) == (str(guard.guard.substitute(sizes)) == "True"), sizes


def test_body_cues_are_read_only_while_the_name_is_the_parameter() -> None:
    def rank(body: str) -> int | None:
        found = [fn for fn in infer_source(_source("x", body), default_dtype="F64").functions if fn.name == "f"]
        return len(found[0].params["x"].dims) if found and "x" in found[0].params else None

    assert rank("b, n, k = x.shape\nreturn x * 2") == 3
    assert rank("x = x * 2\nx = x.copy()\nb, n, k = x.shape\nreturn x * 2") == 3
    assert rank("n, k = x.shape\nx = x[None]\nb, n, k = x.shape\nreturn x * 2") == 2
    assert rank("x = x[None]\nb, n, k = x.shape\nreturn x * 2") is None
    assert rank("x, y = x[None], 1\nassert x.ndim == 3\nreturn x * 2") is None


_ANY_RANK = [
    # Each function runs for a vector and for a matrix, so no rank is right for `x`.
    "if x.ndim == 1:\n    return x - x.mean()\nn, d = x.shape\nreturn x - x.mean(axis=0)",
    "if x.ndim == 1:\n    (n,) = x.shape\nelse:\n    n, d = x.shape\nreturn x * 2",
    "if len(x.shape) == 2:\n    x.transpose((1, 0))\nreturn x * 2",
    "if np.ndim(x) == 1:\n    return x\nreturn x.transpose((1, 0))",
    "if flag:\n    n, d = x.shape\nreturn x * 2",
    "if flag:\n    assert x.ndim == 2\nreturn x * 2",
    "if flag:\n    if x.ndim != 2:\n        raise ValueError\nreturn x * 2",
    "if not flag:\n    return x\nn, d = x.shape\nreturn x * 2",
    "try:\n    n, d = x.shape\nexcept ValueError:\n    pass\nreturn x * 2",
    "for _ in range(flag):\n    n, d = x.shape\nreturn x * 2",
    "y = x.transpose((1, 0)) if x.ndim == 2 else x\nreturn y",
    "flag and x.transpose((1, 0))\nreturn x * 2",
    "[x.transpose((1, 0)) for _ in range(flag)]\nreturn x * 2",
    "match x.ndim:\n    case 1:\n        return x\nn, d = x.shape\nreturn x * 2",
]


@pytest.mark.parametrize("body", _ANY_RANK)
def test_a_rank_in_a_branch_is_not_the_rank_of_each_call(body: str) -> None:
    src = _source("x, flag=False", body)
    scope: dict[str, Any] = {}
    exec(src, scope)
    for shape in ((4,), (4, 3), (1,), (5, 5)):
        scope["f"](np.ones(shape))
    found = [fn for fn in infer_source(src, default_dtype="F64").functions if fn.name == "f"]
    assert not found or "x" not in found[0].params


def test_a_rank_that_each_call_needs() -> None:
    def rank(body: str, calls: str = "") -> int | None:
        src = _source("x, flag=False", body) + calls
        found = [fn for fn in infer_source(src, default_dtype="F64").functions if fn.name == "f"]
        return len(found[0].params["x"].dims) if found and "x" in found[0].params else None

    unpack = "n, d = x.shape\n"
    assert rank(f"{unpack}if flag:\n    return x\nreturn x * 2") == 2
    assert rank(f"with nullcontext():\n    {unpack}return x * 2") == 2
    assert rank(f"try:\n    {unpack}finally:\n    flag = 1\nreturn x * 2") == 2
    assert rank(f"if flag:\n    flag = 2\n{unpack}return x * 2") == 2
    assert rank(f"if x is None:\n    return None\n{unpack}return x * 2") == 2
    assert rank("if x.ndim != 2:\n    text = 'no'\n    raise ValueError(text)\nreturn x * 2") == 2
    # A call shows the rank when the body does not, and a call with another rank than each call needs is an error.
    assert rank("if flag:\n    n, d = x.shape\nreturn x * 2", "f(np.ones(3))\n") == 1
    assert rank(f"{unpack}return x * 2", "f(np.ones(3))\n") == 2
    # The function has a branch for vectors, which a call in another file can use.
    assert rank("if x.ndim == 1:\n    return x\nreturn x * 2", "f(np.ones((3, 2)))\n") is None
    assert rank("if flag < x.ndim:\n    flag = 1\nreturn x * 2", "f(np.ones((3, 2)))\n") == 2


_NO_AXES = [
    # A number in NumPy, which `F64[()]` does not take.
    "x[0]", "x[-1]", "x.sum(axis=0)", "np.max(x, axis=(0,))", "np.mean(x, axis=-1)", "x.argmax(0)",
    "np.argmin(x, axis=0)", "x @ x", "np.dot(x, x)", "x.dot(x)", "np.inner(x, x)", "np.vecdot(x, x)", "x[0] + 1",
    "x[0] * x[1]", "-x[0]", "np.exp(x[0])", "x[0].copy()", "x[0].T", "x[0].astype(np.float32)", "x[0, ...] + 1",
    "np.exp(x[0, ...])", "np.clip(x[0], 0, 1)", "x.sum(axis=0).reshape(())",
    # An array with no axes.
    "x[0, ...]", "x[0, ...].copy()", "x[0, ...].T", "x[:1].reshape(())", "np.where(x[0] > 0, x[0], x[1])",
    "np.tensordot(x, x, axes=1)", "np.broadcast_to(x[0], ())", "np.zeros(())",
]


@pytest.mark.parametrize("expr", _NO_AXES)
def test_a_numpy_number_is_no_array(expr: str) -> None:
    src = _source("x", f"(n,) = x.shape\nreturn {expr}")
    scope: dict[str, Any] = {}
    exec(src, scope)
    out = scope["f"](np.ones(3))
    assert out.shape == ()
    assert _returned(src) == (() if isinstance(out, np.ndarray) else None)


@pytest.mark.parametrize("expr, expected", [
    ("x[1:]", 'F64["n-1 m"]'),
    ("x[2:]", 'F64["n-2 m"]'),
    ("np.diff(x, 2, 0)", 'F64["n-2 m"]'),
    ("x[1:-1, 1:-1]", 'F64["n-2 m-2"]'),
])
def test_a_second_run_changes_nothing(expr: str, expected: str) -> None:
    src = _source("x", f"n, m = x.shape\nreturn {expr}")
    first = infer_source(src, default_dtype="F64").source_out
    assert f'def f(x: F64["n m"]) -> {expected}:' in first
    assert infer_source(first, default_dtype="F64").source_out == first


_CALLED_WITH_ONE = [
    # params, returned expression, shapes of the call, parameters, return
    ("a", "np.broadcast_to(a, (a.shape[0], 5))", [(4, 1)], ["n int"], "n 5"),
    ("a, b", "np.broadcast_to(a, b.shape)", [(1, 3), (4, 3)], ["int int", "n m"], "n m"),
    ("a", "a + np.ones(5)", [(4, 1)], ["n int"], "n int"),
    ("a, b", "a + b", [(4, 3), (1, 3)], ["n m", "int m"], None),
    ("a, b", "a + b", [(4, 3), (4, 3)], ["n m", "n m"], "n m"),
    ("a, b", "a + b", [(1, 3), (1, 3)], ["n m", "n m"], "n m"),
    ("a", "a + np.ones(5)", [(4, 5)], ["n 5"], "n 5"),
    # A size of 1 that the function does not take is an error at the call.
    ("a", "a @ np.ones((5, 2))", [(4, 1)], ["n 5"], "n 2"),
]


@pytest.mark.parametrize("params, expr, shapes, axes, returned", _CALLED_WITH_ONE)
def test_a_call_with_size_one(
    params: str, expr: str, shapes: list[tuple[int, ...]], axes: list[str], returned: str | None
) -> None:
    call = f"f({', '.join(f'np.ones({shape})' for shape in shapes)})\n"
    found = next(fn for fn in infer_source(_source(params, f"return {expr}") + call).functions if fn.name == "f")
    assert [" ".join(spec.dims) for spec in found.params.values()] == axes
    assert (None if found.returns is None else " ".join(found.returns.dims)) == returned


def test_call_sites_use_what_the_name_holds_at_the_call() -> None:
    def rank(calls: str) -> int | None:
        src = f"import numpy as np\n\ndef g(q):\n    return q * 2\n\n{calls}\n"
        found = [fn for fn in infer_source(src).functions if fn.name == "g"]
        return len(found[0].params["q"].dims) if found and "q" in found[0].params else None

    assert rank("a = np.zeros((3, 4))\ng(a)") == 2
    assert rank("a, b = np.zeros((3, 4)), 1\ng(a)") == 2
    assert rank("a = np.zeros((3, 4))\na = g(a)") == 2
    assert rank("a = np.zeros((3, 4))\nwith open('f'):\n    g(a)") == 2
    assert rank("a = np.zeros((3, 4))\na = load()\ng(a)") is None
    assert rank("a = np.zeros((3, 4))\na, *rest = load()\ng(a)") is None
    assert rank("a = np.zeros((3, 4))\nfor a in load():\n    g(a)") is None
    assert rank("a = np.zeros((3, 4))\ndef h(a):\n    g(a)") is None


_G = "def g(b):\n    (hid,) = b.shape\n    return b\n"
_METHOD = "    def g(self, b):\n        (hid,) = b.shape\n        return b\n"


@pytest.mark.parametrize("before, annotation", [
    # The ready-made dim, where the module has no other `hid`.
    ("", "F64[hid]"),
    ("from numty import hid\n", "F64[hid]"),
    ("from numty.jax import hid\n", "F64[hid]"),
    ("from typing import TypeVar\nhid = TypeVar('hid', bound=int)\n", "F64[hid]"),
    # A name that the module uses for something else.
    ("hid = 64\nimport os\n", "F64[n]"),
    ("from math import pi as hid\n", "F64[n]"),
    ("for hid in range(3):\n    pass\n", "F64[n]"),
    ("def setup():\n    global hid\n    hid = 64\n\nsetup()\n", "F64[n]"),
    ("hid = 64\nn = 3\n", "F64[m]"),
    ("F64 = np.float64\n", "_numty.F64[hid]"),
    ("if True:\n    F64 = 3\n", "_numty.F64[hid]"),
    ("from numty.jax import F64\n", "_numty.F64[hid]"),
])
def test_names_that_the_module_has(before: str, annotation: str, tmp_path: Path) -> None:
    """The annotated module runs, checks, and has its own names."""
    if "numty.jax" in before:
        pytest.importorskip("jax")
    src = f"import numpy as np\n{before}{_G}"
    out = infer_source(src, default_dtype="F64").source_out
    assert f"def g(b: {annotation}) -> {annotation}:" in out
    old: dict[str, Any] = {}
    new: dict[str, Any] = {}
    exec(src, old)
    exec(out, new)
    assert {name: type(old[name]) for name in ("hid", "F64") if name in old} == {
        name: type(new[name]) for name in ("hid", "F64") if name in old
    }
    assert new["g"](np.ones(4)).shape == (4,)
    path = tmp_path / "names_out.py"
    path.write_text(out)
    checked = run_mypy(path)
    assert checked.returncode == 0, checked.stdout


@pytest.mark.parametrize("body, annotation", [
    ("    hid = 64\n", "F64[n]"),
    ("    def hid(self): ...\n", "F64[n]"),
    ("    F64 = np.float64\n", "_numty.F64[hid]"),
    ("    size = 3\n", "F64[hid]"),
])
def test_names_that_the_class_has(body: str, annotation: str) -> None:
    """The annotations of a method are read in the body of the class."""
    out = infer_source(f"import numpy as np\nclass A:\n{body}{_METHOD}", default_dtype="F64").source_out
    assert f"def g(self, b: {annotation}) -> {annotation}:" in out
    exec(out, {})


def test_bound_names() -> None:
    def names(code: str) -> set[str]:
        return bound_names(ast.parse(code).body[0])

    assert names("a, (b, *c), d[0], e.x = v") == {"a", "b", "c"}
    assert names("for i, x in y:\n    z = (w := i)") == {"i", "x", "z", "w"}
    assert names("t = [i for i in y if (w := i)]") == {"t", "w"}
    assert names("def g(p):\n    nonlocal x\n    x = q = 1") == {"g", "x"}
    assert names("try:\n    pass\nexcept E as e:\n    import a.b, c as d") == {"e", "a", "d"}
    assert names("match v:\n    case [x, *y, {'k': z, **r}] as w:\n        pass") == {"x", "y", "z", "r", "w"}
    assert names("x.shape = (3, -1)") == {"x"}
    assert names("f = lambda q: (z := q)") == {"f"}
    branch = ast.parse("if c:\n    p = x.T\n    q = p * 2\n    eps = 1").body[0]
    values = [(name, value and ast.unparse(value)) for name, value in value_bindings(branch)]
    assert values == [("p", "x.T"), ("q", "p * 2"), ("eps", "1")]
    assert nonlocal_names(branch) == set()


_CONFIG = "batch = 32\nn = 7\nseq = 5\nF64 = 'text'\n"
_READS_CONFIG = """import numpy as np
from config import *

def center(x):
    (batch,) = x.shape
    return x - 1

def flat(x):
    (n,) = x.shape
    return x - 1

def last(x):
    (seq,) = x.shape
    return x * 2

def scale(x):
    b, d = x.shape
    return x / batch + n * len(F64)
"""


@pytest.mark.parametrize("whole_repo", [True, False])
def test_names_of_a_star_import(whole_repo: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The names that the module reads from `config` stay what they are there."""
    (tmp_path / "config.py").write_text(_CONFIG)
    (tmp_path / "model_of_config.py").write_text(_READS_CONFIG)
    if whole_repo:
        res = infer_repo([tmp_path], default_dtype="F64", harvest=False)
        out = res.files[tmp_path / "model_of_config.py"].source_out
    else:
        out = infer_source(_READS_CONFIG, default_dtype="F64").source_out
    # `seq` is not read here. Only the whole repository shows that `config` has it.
    names = re.findall(r"x: _numty\.F64\[(\w+)\]", out)
    assert len(names) == 3 and not {"batch", "n"} & set(names) and ("seq" in names) != whole_repo, out
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.delitem(sys.modules, "config", raising=False)
    scope: dict[str, Any] = {}
    exec(out, scope)
    assert (scope["batch"], scope["n"], scope["F64"]) == (32, 7, "text")
    np.testing.assert_allclose(scope["scale"](np.ones((2, 2))), 1 / 32 + 28)


def test_names_of_a_star_import_of_numty() -> None:
    src = "from numty import *\n\ndef f(x):\n    (batch,) = x.shape\n    return x * 1\n\ndef g(y: F64[hid]): ...\n"
    assert "def f(x: F64[batch]) -> F64[batch]:" in infer_source(src, default_dtype="F64").source_out


def test_names_of_a_module_with_a_star_import_of_this_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A size gets no name that the importers have: the star import would put a ``TypeVar`` in its place."""
    body = "(x, y):\n    assert x.ndim == 1\n    assert y.ndim == 1\n    return x[:, None] * y\n"
    (tmp_path / "star_ops.py").write_text(f"def outer{body}")
    (tmp_path / "star_middle.py").write_text("m = 5\nfrom star_ops import *\n")
    (tmp_path / "star_listed.py").write_text(f"__all__ = ['row']\n\ndef row{body}")
    app = "n = 9\nfrom star_middle import *\nfrom star_listed import *\ntotal = n + m\n"
    (tmp_path / "star_app.py").write_text(app)
    res = infer_repo([tmp_path], default_dtype="F64", harvest=False)
    dims = {path.stem: fn.params["x"].dims + fn.params["y"].dims for path, r in res.files.items() for fn in r.functions}
    assert not {"n", "m"} & set(dims["star_ops"])
    assert dims["star_listed"] == ("n", "m")  # `__all__` keeps them in
    for path, result in res.files.items():
        path.write_text(result.source_out)
    monkeypatch.syspath_prepend(tmp_path)
    scope: dict[str, Any] = {}
    exec(app, scope)
    assert scope["total"] == 14


@pytest.mark.parametrize("own, expected", [
    ("F64 = np.float64", 'x: _numty.F64["n m"]) -> _numty.F64["n m"]'),
    ("from numty.torch import F64", 'x: _numty.F64["n m"]) -> _numty.F64["n m"]'),
    ("from numty import F64", 'x: F64["n m"]) -> F64["n m"]'),
    ("F32 = np.float32", 'x: F64["n m"]) -> F64["n m"]'),
])
def test_heads_in_a_module_with_a_star_import_of_this_one(
    own: str, expected: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The star import of an importer would put the ``F64`` of ``numty`` in the place of its own."""
    if "torch" in own:
        pytest.importorskip("torch")
    (tmp_path / "head_ops.py").write_text("def twice(x):\n    n, m = x.shape\n    return x * 2\n")
    name = "F32" if "F32" in own else "F64"
    app = f"import numpy as np\n{own}\nbefore = {name}\nfrom head_ops import *\nsame = before is {name}\n"
    (tmp_path / "head_app.py").write_text(app)
    res = infer_repo([tmp_path], default_dtype="F64", verify=True)
    assert res.verified is True, res.verify_diagnostics
    out = res.files[(tmp_path / "head_ops.py").resolve()].source_out
    assert f"def twice({expected}:" in out
    (tmp_path / "head_ops.py").write_text(out)
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.delitem(sys.modules, "head_ops", raising=False)
    scope: dict[str, Any] = {}
    exec(app, scope)
    assert scope["same"] is True

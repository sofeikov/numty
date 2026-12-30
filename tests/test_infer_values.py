"""numty_infer and the guards read what a name holds, which helper a call runs, and what code runs after a `return`.

Each function also runs in NumPy, and must return the inferred shape, or
raise where the guard says that it does.
"""
from __future__ import annotations

import importlib
import itertools
import re
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from numty_infer import _dtypes, infer_repo, infer_source
from numty_infer._guards import guard_for_source
from tests.test_static import run_mypy

_HEADER = "import functools\nimport math\nimport numpy as np\nfrom numty import F64\n\n"
_XY = 'x: F64["N K"], y: F64["M K"]'


def _source(params: str, body: str, before: str = "") -> str:
    lines = "".join(f"    {line}\n" for line in body.split("\n"))
    return f"{_HEADER}{before}\n\ndef f({params}):\n{lines}"


def _calls(src: str, params: str) -> list[tuple[dict[str, int], Any]]:
    """What ``f`` returns for each choice of sizes, and the exception where it raises one about shapes."""
    scope: dict[str, Any] = {}
    exec(src, scope)
    shapes = [spec.split() for spec in re.findall(r'F64\["([^"]*)"\]', params)]
    names = sorted({name for shape in shapes for size in shape for name in re.findall(r"[A-Z]", size)})
    out: list[tuple[dict[str, int], Any]] = []
    for values in itertools.product((0, 1, 2, 3, 4), repeat=len(names)):
        sizes = dict(zip(names, values))
        try:
            out.append((sizes, scope["f"](*(np.ones([eval(size, {}, sizes) for size in shape]) for shape in shapes))))
        except (ValueError, IndexError) as error:
            out.append((sizes, error))
        except TypeError:
            continue  # the function raises it itself
    return out


# --- What runs after a branch that returns ------------------------------------------------

_GUARDS = [
    # Two empty arrays never reach `x + y`.
    ("if x.shape[0] == 0 or y.shape[0] == 0:\n    return None\nreturn x + y", True),
    ("if x.shape[0] % 2 == 1:\n    return x\nreturn x.reshape(2, -1, x.shape[1])", True),
    ("if x.shape[0] == 1:\n    return x\nelif y.shape[0] == 1:\n    return y\nreturn x + y", True),
    ("if x.shape[0] >= 2:\n    if y.shape[0] >= 2:\n        return x + y\nreturn x @ y.T", True),
    ("if x.shape[0] >= 2:\n    if y.shape[0] >= 2:\n        return x\n    x = x[:1]\nreturn x + y", True),
    ("if x.shape[0] == 1:\n    z = x[0]\nelse:\n    return x\nreturn z + y", True),
    ("if x.shape[0] == 1:\n    return x + y\nelse:\n    x = x.T\nreturn x @ x.T", True),
    ("if x.shape[0] < 2:\n    x = x * 2\n    raise TypeError(x)\nreturn x @ y.T", True),
    ("if flag:\n    return x + y\nreturn x + y", True),
    # A NumPy number is not written in place.
    ("if x.shape[0] == 0:\n    return y\ntotal = x.sum()\ntotal += y\nreturn total", True),
    ("return x.max(axis=0, initial=0.0) + y", True),
    ("return np.percentile(x + 1, 50, axis=1)", True),
    ("return x.reshape(4, -1) / math.sqrt(2)", True),
    ("n = round(x.shape[1] / 2)\nreturn (x * n + y) * np.sqrt(len(x) + 1)", True),
    ("return x * float(x.max()) + y", True),
    ("m = max(x.max(), 1e-8)\nreturn x / m + y", True),
    ("return x * float(y) + y", False),
    ("out = np.zeros(x.shape)\nout += x\nreturn out + y", True),
    ("return np.sort(x, axis=None).reshape(4, -1)", True),
    ("return np.diff(x, axis=0, prepend=0) + x", False),
    # What a call needs depends on `flag`, which a guard cannot read.
    ("if flag:\n    return x\nreturn x + y", False),
    ("if flag:\n    return x + y\nreturn x", False),
    ("if flag:\n    x + y\nreturn x", False),
    # When x.shape[0] == 1, `x + y` already succeeds for every M and K, so the guard does not depend on `flag`.
    ("if flag:\n    if x.shape[0] == 1:\n        return x\nreturn x + y", True),
]


@pytest.mark.parametrize("body, complete", _GUARDS)
def test_guard_after_a_return(body: str, complete: bool) -> None:
    src = _source(f"{_XY}, flag=False", body)
    guard = guard_for_source(src, "f")
    assert guard is not None
    assert guard.complete == complete
    if complete:
        for sizes, out in _calls(src, _XY):
            assert isinstance(out, Exception) == (str(guard.guard.substitute(sizes)) == "False"), sizes


def test_many_returns_give_an_incomplete_guard() -> None:
    body = "".join(f"if x.shape[0] == {n}:\n    return x\n" for n in range(12)) + "return x + y"
    guard = guard_for_source(_source(_XY, body), "f")
    assert guard is not None
    assert not guard.complete


# --- Names, helpers and calls -------------------------------------------------------------

_HELPERS = """
from math import pi
TABLE = np.ones((3, 1, 1))
GROWN = 1.0
try:
    from missing_config import MAYBE
except ImportError:
    MAYBE = 2.0

def grow():
    global GROWN
    GROWN = np.ones((3, 1, 1))
SCALE = 2.5
LIMIT = SCALE * 2

def first(p):
    return p[0]

def turned(p):
    return p

def turned(p):
    return p.T

@functools.cache
def scale():
    return 2.0

@functools.partial(np.vectorize, signature="(n)->()")
def total(p):
    return np.sum(p)

def less(p, q=1.0):
    return p - q
"""
_X = 'x: F64["N 3"]'
_RETURNS = [
    # A name that holds a number leaves the shape as it is.
    ("eps = 1.0\nreturn x + eps", ("N", "3")),
    ("d = x.shape[1]\nreturn x / np.sqrt(d)", ("N", "3")),
    ("n = len(x) * 0.5\nreturn x * n", ("N", "3")),
    ("s = math.sqrt(3)\ns *= 2\nreturn x * s", ("N", "3")),
    ("if flag:\n    s = 1\nelse:\n    s = 2.0\nreturn x * s", ("N", "3")),
    ("t = 0.0\nfor i in range(3):\n    t += i\nreturn x * t", ("N", "3")),
    ("t = x.sum()\nreturn x - t", ("N", "3")),
    ("t = 2 if flag else 1.0\nreturn x / t", ("N", "3")),
    ("return x * SCALE", ("N", "3")),
    ("return x * LIMIT", ("N", "3")),
    ("return x * flag", ("N", "3")),
    # A name whose value is not followed can hold an array.
    ("idx = np.array([0, 0])\npicked = x.T[idx]\nreturn x[0] - picked[:, :1]", None),
    ("w = x if flag else x[0]\nreturn x[0] + w", None),
    ("w = x[0] if flag else x\nreturn x[0] + w", None),
    ("w = np.array([[1.], [2.]])\nreturn x[0] * w", None),
    ("w = np.linalg.norm(x, axis=1, keepdims=True)\nreturn x[0] / w", None),
    ("w = SimpleNamespace(a=x)\nreturn x[0] * w.a", None),
    ("if flag:\n    w = 1.0\nelse:\n    w = np.array([[1.], [2.]])\nreturn x[0] * w", None),
    ("t = 0.0\nfor row in list(x):\n    t = t + row[:, None]\nreturn x[0] + t", None),
    ("prev, cur = 1, 1\nfor i in range(3):\n    prev, cur = cur, cur * x[:, :1]\nreturn x[:, 0] * prev", None),
    ("w = 1\nwith np.errstate(divide='ignore'):\n    w = x.sum(axis=1, keepdims=True)\nreturn x[:, 0] / w", None),
    ("loss = x[0] @ x[0]\nloss += x.sum(axis=1)\nreturn loss", ("N",)),
    ("s = x[0, 0]\ns *= x\nreturn s", ("N", "3")),
    ("out = np.zeros(x.shape)\nreturn out + x", ("N", "3")),
    ("return x * pi", ("N", "3")),
    ("return x * GROWN", None),
    ("return x * MAYBE", None),
    ("return np.linalg.matmul(x, x.T)", None),
    ("return np.clip(x, x.min(axis=0), x.max())", ("N", "3")),
    ("return np.clip(x, *(0, 1))", None),
    ("lo, hi = np.percentile(x, 1), np.percentile(x, 99)\nreturn np.clip(x, lo, hi)", ("N", "3")),
    ("return np.quantile(x, 0, axis=1)", ("N",)),
    ("return np.quantile(x, [0.1, 0.9], axis=1)", None),
    ("return np.sort(x, axis=None)", ("3*N",)),
    ("return np.sort(x)", ("N", "3")),
    ("return x + TABLE", None),
    ("return np.add(x, TABLE)", None),
    ("return np.clip(x, TABLE, None)", None),
    ("return np.where(x > 0, x, TABLE)", None),
    ("return x > TABLE", None),
    ("return less(x, TABLE)", None),
    ("return less(x)", ("N", "3")),
    ("return less(x, 2)", ("N", "3")),
    # The helper that the call runs.
    ("return first(x)", ("3",)),
    ("return turned(x)", ("3", "N")),
    ("return x * scale()", None),
    ("return total(x)", None),
    ("def first(p):\n    return p.T\nreturn first(x)", None),
    ("first = lambda p: p.T\nreturn first(x)", None),
    ("return (lambda first: first(x))(np.transpose)", None),
    # Only a comparison gives an array.
    ("return x is None", None),
    ("return 0.0 in x", None),
    ("return x > 1", ("N", "3")),
    ("return x == x", ("N", "3")),
    # `keepdims` by position, and `out`.
    ("return np.sum(x, 1, None, None, True)", ("N", "1")),
    ("return np.max(x, 0, None, True)", ("1", "3")),
    ("return x.sum(1, None, None, True)", ("N", "1")),
    ("return x.max(1, None, True)", ("N", "1")),
    ("buf = np.zeros((2, 3))\nreturn np.add(x[0], 1, out=buf)", ("2", "3")),
    ("buf = np.zeros((2, 3))\nreturn np.exp(x[0], buf)", ("2", "3")),
    ("return np.add(x[0], 1, out=TABLE[0] * np.ones((2, 3)))", None),
    # NumPy writes into the array on the left.
    ("y = np.zeros((4, 3))\ny += x[0]\nreturn y", ("4", "3")),
]


@pytest.mark.parametrize("body, expected", _RETURNS)
def test_return_shape(body: str, expected: tuple[str, ...] | None) -> None:
    src = _source(f"{_X}, flag=False", body, "from types import SimpleNamespace\n" + _HELPERS)
    found = next(fn for fn in infer_source(src, default_dtype="F64").functions if fn.name == "f")
    assert (None if found.returns is None else found.returns.dims) == expected
    returned = [(sizes, out) for sizes, out in _calls(src, _X) if not isinstance(out, Exception)]
    assert returned
    if expected is not None:
        for sizes, out in returned:
            assert out.shape == tuple(eval(size, {}, sizes) for size in expected)


@pytest.mark.parametrize("body, _expected", [case for case in _RETURNS if case[1] is None and "y" not in case[0]])
def test_guard_does_not_reject_a_call_that_runs(body: str, _expected: None) -> None:
    src = _source(f"{_X}, flag=False", body, "from types import SimpleNamespace\n" + _HELPERS)
    guard = guard_for_source(src, "f")
    assert guard is not None
    for sizes, out in _calls(src, _X):
        if guard.complete and not isinstance(out, Exception):
            assert str(guard.guard.substitute(sizes)) == "True", sizes


@pytest.mark.parametrize("body", [
    "x += y\nreturn x",
    "t = 0\nt += x + y\nreturn t",
    "t = 0.0\nt += x\nt = t + y\nreturn t",
    "np.sum(x, axis=0, keepdims=True) + y\nreturn x + y",
])
def test_guard_of_each_operation(body: str) -> None:
    src = _source(_XY, body)
    guard = guard_for_source(src, "f")
    assert guard is not None
    assert guard.complete
    for sizes, out in _calls(src, _XY):
        assert isinstance(out, Exception) == (str(guard.guard.substitute(sizes)) == "False"), sizes


@pytest.mark.parametrize("calls, expected", [
    ("[g(x) for x in x]", None),
    ("[g(x) for y in x]", ("3", "4")),
    ("def h():\n    g = len\n    return g(np.zeros((3, 4)))", None),
    ("def h(g):\n    return g(np.zeros((3, 4)))", None),
])
def test_call_sites(calls: str, expected: tuple[str, ...] | None) -> None:
    src = f"import numpy as np\n\ndef g(q):\n    return q * 2\n\nx = np.zeros((3, 4))\n{calls}\n"
    found = next((fn for fn in infer_source(src).functions if fn.name == "g"), None)
    assert (None if found is None or "q" not in found.params else len(found.params["q"].dims)) == (
        None if expected is None else len(expected)
    )


@pytest.mark.parametrize("expr, options", [
    ("np.sum(x, axis=0, **options)", {"keepdims": True}),
    ("x.sum(axis=0, **options)", {"keepdims": True}),
    ("x.argmax(axis=0, **options)", {"keepdims": True}),
    ("np.exp(x[0], **options)", {"out": np.zeros((2, 3))}),
    ("np.concatenate([x, x], **options)", {"axis": 1}),
    ("np.sum(x, 0, *options)", (None, None, True)),
])
def test_unpacked_arguments(expr: str, options: Any) -> None:
    """``**options`` can change the shape, and the operands still say what they need."""
    src = f"import numpy as np\n\ndef f(x, y, options):\n    n, m = x.shape\n    y @ x\n    return {expr}\n"
    found = infer_source(src, default_dtype="F64").functions[0]
    assert found.returns is None and found.params["x"].dims == ("n", "m")
    plain = infer_source(re.sub(r", \*+options", "", src), default_dtype="F64").functions[0]
    assert plain.returns is not None
    scope: dict[str, Any] = {}
    exec(src, scope)
    x, nothing = np.ones((4, 3)), type(options)()
    assert scope["f"](x, np.ones((2, 4)), options).shape != scope["f"](x, np.ones((2, 4)), nothing).shape
    annotated = src.replace("(x, y, options)", '(x: F64["N 3"], y: F64["K N"], options)')
    guard = guard_for_source("from numty import F64\n" + annotated, "f")
    assert guard is not None and not guard.complete


def test_an_unpacked_dtype_at_a_call() -> None:
    src = "import numpy as np\n\ndef g(q):\n    return q * 2\n\ng(np.zeros((3, 4){}))\n"
    known, unknown = (infer_source(src.format(more)).functions[0] for more in ("", ", **options"))
    assert known.params["q"].head == "F64"
    assert not unknown.params


def test_generators_and_coroutines(tmp_path: Path) -> None:
    """A call gives no array, so neither the function nor a caller gets the shape of the ``return``."""
    out = infer_source(
        "import numpy as np\n\n"
        "def rows(x):\n    n, m = x.shape\n    yield x\n    return x.T\n\n"
        "def chained(x):\n    n, m = x.shape\n    y = yield from rows(x)\n    return x\n\n"
        "async def later(x):\n    n, m = x.shape\n    return x.T\n\n"
        "def lazy(x):\n    n, m = x.shape\n    keep = lambda: (yield x)\n    return x.T\n\n"
        "def uses(x):\n    n, m = x.shape\n    return rows(x)\n\n"
        "def waits(x):\n    n, m = x.shape\n    return later(x)\n",
        default_dtype="F64",
    ).source_out
    assert dict(re.findall(r'def (\w+)\(x: F64\["n m"\]\)(.*):', out)) == {
        "rows": "", "chained": "", "later": ' -> F64["m n"]', "lazy": ' -> F64["m n"]', "uses": "", "waits": "",
    }
    path = tmp_path / "generators_out.py"
    path.write_text(out)
    checked = run_mypy(path)
    assert checked.returncode == 0, checked.stdout


@pytest.mark.parametrize("params, body, header", [
    ("x, w=None", "if w is None:\n        return x\n    return x * w", "x: F64[n], w: F64[n] | None = None):"),
    ("x, *, w = None", "assert w is not None\n    return x * w", "x: F64[n], *, w: F64[n] | None = None) -> F64[n]:"),
    # The default comes back as it is.
    ("x, w=None", "return w", "x: F64[n], w: F64[m] | None = None):"),
    # No array has the size of every call, and a number is no array.
    ("x, w=np.ones(1)", "return x * w", "x: F64[n], w=np.ones(1)):"),
    ("x, w=np.ones(1)", "return x * 2", "x: F64[n], w=np.ones(1)) -> F64[n]:"),
    ("x, w=0.0", "return x * w", "x: F64[n], w=0.0):"),
    ("x, w=1", "return x * 2", "x: F64[n], w=1) -> F64[n]:"),
    ("x, w=()", "return x * 2", "x: F64[n], w=()) -> F64[n]:"),
])
def test_defaults_of_arrays(params: str, body: str, header: str, tmp_path: Path) -> None:
    calls = "f(np.ones(3), w=np.ones(3))\nf(np.ones(5), w=np.ones(5))\n"
    out = infer_source(f"import numpy as np\n\ndef f({params}):\n    {body}\n\n{calls}").source_out
    assert f"def f({header}" in out, out
    exec(out, {})
    path = tmp_path / "defaults_out.py"
    path.write_text(out + ("f(np.ones(3))\n" if "is not None" not in body else ""))
    checked = run_mypy(path)
    assert ("[return-value]" not in checked.stdout) and checked.returncode == 0, checked.stdout
    if "x * w" in body and "None" in params:
        path.write_text(out + "f(np.ones(3), w=np.ones(4))\n")
        assert "call-site shape conflict for 'n': 3" in run_mypy(path).stdout


def test_a_call_of_a_decorated_function_does_not_say_what_its_body_gets() -> None:
    src = (
        "import jax\nimport jax.numpy as jnp\n\n@{}\ndef g(q):\n    return q * 2\n\n"
        "g(jnp.zeros((3, 4)))\n"
    )
    assert len(infer_source(src.format("jax.jit")).functions[0].params["q"].dims) == 2
    assert not any(fn.params for fn in infer_source(src.format("jax.vmap")).functions)


@pytest.mark.parametrize("setup, expected", [
    ("self.fc = nn.Linear(4, 8)", "8"),
    ("width = 8\n        self.fc = nn.Linear(4, width)", "8"),
    ("self.fc = nn.Linear(4, 8)\n        if wide:\n            self.fc = nn.Linear(4, 16)", None),
    ("width = 8\n        if wide:\n            width = 16\n        self.fc = nn.Linear(4, width)", None),
    ("self.fc = nn.Linear(4, 8)\n        self.fc = make(wide)", None),
    ("self.fc = nn.Linear(4, 8)\n        self.fc, self.n = make(wide), 1", None),
    ("self.fc = nn.Linear(4, 8)\n\n    def widen(self):\n        self.fc = nn.Linear(4, 16)", None),
    ("self.fc = nn.Sequential(nn.Linear(4, 8), nn.ReLU())", "8"),
    ("self.fc = nn.Sequential(nn.Linear(4, 8))\n        self.fc.append(nn.Linear(8, 2))", None),
    ("self.fc = nn.Sequential(nn.Linear(4, 8))\n        self.fc[0] = nn.Linear(4, 2)", None),
    ("self.fc = nn.Linear(4, 8)\n        self.add_module('fc', nn.Linear(4, 2))", None),
    ("self.fc = nn.Linear(4, 8)\n        setattr(self, 'fc', nn.Linear(4, 2))", None),
    ("self.fc = nn.Linear(4, 8)\n        self.fc.weight = make()", None),
    ("self.e = nn.Embedding(8, 4)\n        self.fc = nn.Linear(4, 8)\n        self.fc.weight = self.e.weight", "8"),
])
def test_layers(setup: str, expected: str | None) -> None:
    src = f"""
import torch.nn as nn

class Net(nn.Module):
    def __init__(self, wide):
        super().__init__()
        {setup}

    def forward(self, x):
        assert x.ndim == 2
        return self.fc(x)
"""
    found = next(fn for fn in infer_source(src).functions if fn.name == "forward")
    assert (None if found.returns is None else found.returns.dims[-1]) == expected


@pytest.mark.parametrize("params, body, header", [
    # The part that is not followed can say that two sizes are equal.
    ("x, w=None", "n, d = x.shape; w = np.ones(n) if w is None else w; return x * w[:, None]",
     'x: F64["n d"], w: F64[int] | None = None'),
    ("x, w=None", "n, d = x.shape\n    if w is None:\n        w = np.full(n, 0.5)\n    return x * w[:, None]",
     'x: F64["n d"], w: F64[int] | None = None'),
    ("x, w=None", "if w is not None:\n        x = x * w[:, None]\n    return x",
     'x: F64["n m"], w: F64[int] | None = None'),
    ("x, w", "w = np.argsort(w); return x[w]", 'x: F64["n m"], w: F64[int]'),
    ("x, w", "print(w)\n    if len(x) == len(x.T):\n        x = x + x.T\n    return x", 'x: F64["int int"], w: F64[n]'),
    ("x, w", "n, d = x.shape; y = x * 2\n    for _ in range(2):\n        y = y * w[:, None]\n    return y",
     'x: F64["n d"], w: F64[int]'),
    ("x, w", "n, d = x.shape; return np.linalg.pinv(x) @ w", 'x: F64["n d"], w: F64[int]'),
    # A step that is followed says it, and so do the names in the body.
    ("x, w", "y = x * w[:, None]\n    if y.sum() > 0:\n        y = y / w[:, None]\n    return y",
     'x: F64["n m"], w: F64[n]'),
    ("x, w", "(k,) = w.shape\n    if k > 9:\n        print(x[:k], w)\n    return x * 2",
     'x: F64["n m"], w: F64[k]) -> F64["n m"]'),
    # No other array is there.
    ("x, w", "for row in range(2):\n        print(x[row].sum(), x.shape == w.shape)\n    return x * 2",
     'x: F64["n m"], w: F64[k]) -> F64["n m"]'),
])
def test_sizes_that_a_part_which_is_not_followed_can_make_equal(
    params: str, body: str, header: str, tmp_path: Path
) -> None:
    src = f"import numpy as np\n\ndef f({params}):\n    {body}\n\nf(np.ones((4, 3)), np.ones(4))\n"
    out = infer_source(src).source_out
    assert f"def f({header}" in out, out
    exec(src, {})
    path = tmp_path / "m.py"
    path.write_text(out)
    assert "argsort" in body or run_mypy(path).stdout.startswith("Success")
    if 'x: F64["n m"], w: F64[n]' in out:
        path.write_text(out + "f(np.ones((4, 3)), np.ones(5))\n")
        assert "call-site shape conflict for 'n': 4" in run_mypy(path).stdout


_NET = """
import torch
import torch.nn as nn

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Linear(4, 6)
        self.fc = nn.Linear(6, 8)

    def forward(self, x):
        assert x.ndim == 2
        return self.fc(self.body(x))
"""


@pytest.mark.parametrize("code, last", [
    ("net = Net()", 8),
    ("net = Net()\nnet.fc = nn.Linear(6, 5)", 5),
    ("net = Net()\nsetattr(net, 'fc', nn.Linear(6, 5))", 5),
    ("net = Net()\nnet.add_module('fc', nn.Linear(6, 5))", 5),
    ("class Trainer:\n    def __init__(self):\n        self.net = Net()\n        self.net.fc = nn.Linear(6, 5)\n\n"
     "net = Trainer().net", 5),
    ("class Wide(Net):\n    def __init__(self):\n        super().__init__()\n        self.fc = nn.Linear(6, 5)\n\n"
     "class Wider(Wide): ...\n\nnet = Wider()", 5),
    # None of these changes the layer of `Net`.
    ("class Other(nn.Module):\n    def __init__(self):\n        self.fc = nn.Linear(6, 5)\n\nnet = Net()", 8),
    ("class Config: ...\n\nconfig = Config()\nconfig.fc = 5\nnet = Net()", 8),
    ("net = Net()\nnet.fc.weight.requires_grad = False\nnet.fc.weight.data *= 0.1", 8),
    ("net = Net()\nnet.fc.weight.data = net.fc.weight.data * 0.1\nnet.fc.bias.data = torch.zeros(8)", 8),
    ("import argparse, pathlib\n\nargs = argparse.Namespace(fc='runs')\nargs.fc = pathlib.Path(args.fc)\n"
     "args.fc = args.fc or None\nnet = Net()", 8),
    ("class Result:\n    def __init__(self):\n        self.fc = []\n\nnet, res = Net(), Result()\n"
     "res.fc.append(1.0)\nres.fc = net(torch.ones(3, 4))\nnames = []\nnames.append('fc')", 8),
    # But each of these can.
    ("net = Net()\nnet.fc.weight.data = torch.zeros(5, 6)\nnet.fc.bias.data = torch.zeros(5)", 5),
    ("class Cut(nn.Module):\n    def forward(self, x):\n        return x[:, :5]\n\nnet = Net()\nnet.fc = Cut()", 5),
    ("make = nn.Linear\nnet = Net()\nnet.fc = make(6, 5)", 5),
    ("net = Net()\nnet.fc = nn.Sequential(net.fc)\nnet.fc.append(nn.Linear(8, 5))", 5),
])
@pytest.mark.parametrize("in_two_files", [True, False])
def test_layers_that_other_code_replaces(code: str, last: int, in_two_files: bool, tmp_path: Path) -> None:
    if in_two_files:
        (tmp_path / "net.py").write_text(_NET)
        (tmp_path / "app.py").write_text(f"import torch\nimport torch.nn as nn\nfrom net import Net\n\n{code}\n")
        functions = infer_repo([tmp_path], harvest=False).files[tmp_path / "net.py"].functions
    else:
        functions = infer_source(f"{_NET}\n{code}\n").functions
    returns = next(fn for fn in functions if fn.qualname == "Net.forward").returns
    assert (None if returns is None else returns.dims[-1]) == ("8" if last == 8 else None)
    torch = pytest.importorskip("torch")
    scope: dict[str, Any] = {}
    exec(f"{_NET}\n{code}\n", scope)
    assert tuple(scope["net"](torch.ones(3, 4)).shape) == (3, last)


# --- The element type of a result ----------------------------------------------------------

_HEADS = ("Bool", "I8", "I16", "I32", "I64", "U8", "U16", "U32", "U64", "F16", "F32", "F64")
_NAMES = {
    "Bool": "bool", "I": "int", "U": "uint", "F": "float",
}
_UNARY = (
    "exp", "sqrt", "sin", "tanh", "log1p", "abs", "floor", "round", "rint", "sign", "square", "reciprocal",
    "negative", "deg2rad", "nan_to_num",
)
_BINARY = ("add", "multiply", "subtract", "divide", "maximum", "floor_divide", "arctan2", "float_power")
_REDUCTIONS = ("sum", "prod", "mean", "std", "var", "max", "any", "cumsum", "cumprod", "logsumexp")
_PYTHON = {"bool": True, "int": 2, "float": 2.5}


@pytest.fixture
def jax_config() -> Iterator[Callable[[bool], Any]]:
    """Gives ``jax.numpy`` with 64-bit types on or off, and puts the setting back."""
    jax = pytest.importorskip("jax")
    before = jax.config.jax_enable_x64

    def numpy_of_jax(x64: bool) -> Any:
        jax.config.update("jax_enable_x64", x64)
        return importlib.import_module("jax.numpy")

    yield numpy_of_jax
    jax.config.update("jax_enable_x64", before)


def _library(name: str, request: pytest.FixtureRequest) -> tuple[Any, str, bool]:
    """A namespace of functions, with the name that numty has for the library."""
    if name == "numpy":
        return np, "numpy", False
    if name == "mlx":
        return pytest.importorskip("mlx.core"), "mlx", False
    if name == "array-api-strict":
        return pytest.importorskip("array_api_strict"), name, False
    if name == "torch":
        return pytest.importorskip("torch"), "torch", False
    x64 = name == "jax64"
    return request.getfixturevalue("jax_config")(x64), "jax", x64


def _head_of(array: Any) -> str:
    name = str(array.dtype).rsplit(".", 1)[-1].rstrip("_")
    if name == "bool":
        return "Bool"
    kind = {"int": "I", "uint": "U", "float": "F", "complex": "C"}[re.sub(r"\d+", "", name)]
    return kind + re.sub(r"\D+", "", name)


@pytest.mark.parametrize("name", ["numpy", "jax32", "jax64", "mlx", "torch", "array-api-strict"])
def test_result_types(name: str, request: pytest.FixtureRequest) -> None:
    """Each rule of `_dtypes` gives what the library gives, or says that it does not know."""
    xp, library, x64 = _library(name, request)
    wrong: list[str] = []
    known = 0

    def check(what: str, run: Any, *heads: str | None) -> None:
        nonlocal known
        try:
            with np.errstate(all="ignore"):
                actual = _head_of(run())
        except Exception:
            return  # the library has no such function for this type
        for head in heads:
            head = "I64" if head == "Intp" else head
            known += head != _dtypes.UNKNOWN_DTYPE
            if head not in (actual, _dtypes.UNKNOWN_DTYPE, "Integer" if actual[0] in "IU" else actual):
                wrong.append(f"{what}: {head}, not {actual}")

    arrays: dict[str, Any] = {}
    for head in _HEADS:
        if name in ("jax32", "mlx") and head == "F64" or name == "jax32" and head in ("I64", "U64"):
            continue  # the library has no array of this type
        dtype = "bool" if head == "Bool" else _NAMES[head[0]] + head[1:]
        dtype = "bool_" if head == "Bool" and not hasattr(xp, "bool") else dtype
        if hasattr(xp, dtype):
            arrays[head] = xp.ones((2, 2), dtype=getattr(xp, dtype))
    for head, x in arrays.items():
        for fn in _UNARY:
            rule = _dtypes.elementwise(fn, head, library, x64=x64)
            check(f"{fn}({head})", lambda: getattr(xp, fn)(x), rule)
        for fn in _REDUCTIONS:
            rule = _dtypes.reduced(fn, head, library, x64=x64)
            check(f"{fn}({head})", lambda: getattr(xp, fn)(x, 0), rule)
        for kind, number in _PYTHON.items():
            plus = [_dtypes.with_number(head, k, library, x64=x64) for k in (kind, "number")]
            over = [_dtypes.with_number(head, k, library, x64=x64, divide=True) for k in (kind, "number")]
            check(f"{head} + {kind}", lambda: x + number, *plus)
            if not (name == "jax64" and head == "Bool"):
                check(f"{head} / {kind}", lambda: x / number, *over)
        if library in ("numpy", "jax"):
            rule = _dtypes.with_number(head, "F64", library, x64=x64)
            check(f"{head} * np.float64", lambda: x * np.float64(2), rule)
        for other, y in arrays.items():
            for fn in _BINARY:
                rule = _dtypes.elementwise_of_two(fn, head, other, library, x64=x64)
                check(f"{fn}({head}, {other})", lambda: getattr(xp, fn)(x, y), rule)
    assert not wrong
    assert known > 150


@pytest.mark.parametrize("expr, expected", [
    ("x + i", "F64"), ("i.mean(axis=0)", "F64"), ("np.exp(i)", "F64"), ("b.sum(axis=0)", "I64"),
    ("i / 2", "F64"), ("i * 2", "I32"), ("i * 2.0", "F64"), ("x * 2.0", "F32"), ("x * np.sqrt(2)", "F64"),
    ("x * np.float32(2)", "F32"), ("i / i", "F64"), ("i > 0", "Bool"), ("np.cumsum(i, axis=0)", "I64"),
    ("np.isnan(x)", "Bool"), ("np.add(i, i)", "I32"), ("np.true_divide(i, i)", "F64"), ("inplace(x, i)", "F32"),
    ("np.where(b, x, 0.0)", "F32"), ("np.clip(x, 0, 1)", "F32"),
])
def test_numpy_types_of_a_function(expr: str, expected: str) -> None:
    src = (
        "import numpy as np\nfrom numty import Bool, F32, I32\n\n"
        "def inplace(p, q):\n    p *= 2\n    return p\n\n"
        f'def f(x: F32["N K"], i: I32["N K"], b: Bool["N K"]):\n    return {expr}\n'
    )
    found = next(fn for fn in infer_source(src).functions if fn.name == "f")
    scope: dict[str, Any] = {}
    exec(src, scope)
    ones = [np.ones((2, 3), kind) for kind in (np.float32, np.int32, np.bool_)]
    assert _head_of(scope["f"](*ones)) == expected
    if "inplace" not in expr:  # a helper with `*=` is not followed
        assert found.returns is not None
        assert found.returns.head == expected


_OTHER = """
import math
import numpy as np
import torch
import jax
import jax.numpy as jnp
from numty.{} import {}

def f(x: {}["N K"], y: {}["N K"]):
    return {}
"""


@pytest.mark.parametrize("head, expr, expected", [
    ("F32", "torch.softmax(x / np.sqrt(x.shape[1]), dim=-1)", ("F32", ("N", "K"))),
    ("I64", "torch.div(x, 2, rounding_mode='floor')", ("I64", ("N", "K"))),
    ("I64", "torch.div(x, 2)", ("F32", ("N", "K"))),
    ("I32", "x - x.sum()", ("I32", ("N", "K"))),
    ("F32", "x * y.sum()", ("F32", ("N", "K"))),
    ("I32", "x * y.sum()", ("F64", ("N", "K"))),
    ("F32", "x * y[0]", ("F64", ("N", "K"))),
    ("I32", "x * math.factorial(3)", ("I32", ("N", "K"))),
    ("F32", "torch.clamp(x, x.min(), x.max())", ("F32", ("N", "K"))),
    ("F32", "x.max(dim=1)[0]", None),
    ("F32", "x.min(dim=1, keepdim=True)[0]", None),
    ("F32", "x.max()", ("F32", ())),
    ("I64", "torch.logsumexp(x, dim=0)", ("F32", ("K",))),
    ("jax.I32", "x.sum(axis=0)", ("I32", ("K",))),
    ("F32", "jnp.exp(x) / np.sqrt(x.shape[1])", ("F32", ("N", "K"))),
    ("I32", "jnp.float_power(x, 2)", ("F32", ("N", "K"))),
    ("I32", "jnp.full((x.shape[0], 3), 0)", ("I32", ("N", "3"))),
    ("I32", "jnp.clip(x, 0.5, 2)", ("F32", ("N", "K"))),
])
def test_other_libraries(head: str, expr: str, expected: tuple[str, tuple[str, ...]] | None) -> None:
    torch, jnp = pytest.importorskip("torch"), pytest.importorskip("jax.numpy")
    library = "jax" if "jnp" in expr or head.startswith("jax.") else "torch"
    head = head.removeprefix("jax.")
    # An import of `F64` from `numty.jax` says that 64-bit types are on.
    heads, second = ("F32, I32", "F32") if library == "jax" else ("F32, F64, I32, I64", "F64")
    src = _OTHER.format(library, heads, head, second, expr)
    found = next(fn for fn in infer_source(src).functions if fn.name == "f")
    assert (None if found.returns is None else (found.returns.head, found.returns.dims)) == expected
    if expected is None:
        return
    scope: dict[str, Any] = {}
    exec(src, scope)
    ones = np.ones((2, 5), {"F32": "f4", "I32": "i4", "I64": "i8"}[head])
    arrays = (jnp if library == "jax" else torch).asarray(ones), torch.ones((2, 5), dtype=torch.float64)
    out = scope["f"](*arrays)
    assert _head_of(out) == expected[0]
    assert tuple(out.shape) == tuple(eval(size, {}, {"N": 2, "K": 5}) for size in expected[1])


@pytest.mark.parametrize("param, expected", [
    ("s", ("N", "3")),
    ("s=1.0", ("N", "3")),
    ("s: float = 1.0", ("N", "3")),
    ("s: int | None = None", ("N", "3")),
    ("s: np.float64", ("N", "3")),
    ("s: Size", ("N", "3")),
    ("s: Scale", ("N", "3")),
    ("s=None", None),
    ("s=np.ones((3, 1, 1))", None),
    ("s: Image", None),
    ("s: Any", None),
    ("s: float | np.ndarray", None),
])
def test_which_parameters_are_numbers(param: str, expected: tuple[str, ...] | None) -> None:
    before = (
        "from typing import Any, TypeVar\nimport numpy.typing as npt\n"
        "Size = TypeVar('Size', bound=int)\ntype Scale = float | int\nImage = npt.NDArray[np.float64]\n"
    )
    for body, kept in (("return x * s", expected), ("t = s.sum(axis=0)\nreturn x[0] * s", None)):
        if kept is None and expected is not None and ":" in param:
            continue  # the annotation says that it is a number
        src = _source(f"{_X}, {param}", body, before)
        found = next(fn for fn in infer_source(src).functions if fn.name == "f")
        assert (None if found.returns is None else found.returns.dims) == kept
        guard = guard_for_source(src, "f")
        assert guard is not None
        assert guard.complete == (kept is not None)


@pytest.mark.parametrize("expr", [
    "x * round(2.7)", "x + round(x.shape[0] / 2)", "x * pow(2, 3)", "x * pow(2, -1)", "x * math.prod([0.5, 2])",
    "x * math.trunc(2.5)", "x * math.sqrt(4)", "x * math.isnan(1.0)", "x * (2 ** -1)", "x * abs(-2)",
    "np.full((x.shape[0], 3), 1)", "np.full((x.shape[0], 3), True)", "np.full((x.shape[0], 3), 1.5)",
    "np.full((x.shape[0], 3), x.max())", "x + np.percentile(x, 50, axis=0)",
])
def test_types_with_python_numbers(expr: str) -> None:
    src = f'import math\nimport numpy as np\nfrom numty import I32\n\ndef f(x: I32["N 3"]):\n    return {expr}\n'
    found = next(fn for fn in infer_source(src).functions if fn.name == "f")
    scope: dict[str, Any] = {}
    exec(src, scope)
    if found.returns is not None:
        assert found.returns.head == _head_of(scope["f"](np.ones((2, 3), np.int32)))
    else:
        assert "pow(2" in expr or "prod" in expr or "**" in expr


_NP = "import math\nimport contextlib\nimport numpy as np\nimport torch\nimport jax\nfrom numty import F32, F64, I32\n"
_TORCH = "import math\nimport numpy as np\nimport torch\nfrom numty.torch import F32, F64, I32\n"
_JAX = "import numpy as np\nimport jax\nimport jax.numpy as jnp\nfrom numty.jax import F32, I32\n"
_MLX = "import numpy as np\nimport mlx.core as mx\nfrom numty.mlx import F32, I32\n"

# Functions, and whether the annotation and the complete guard are there.
_FUNCTIONS = [
    # The arrays choose the library, and not the other parameters.
    (_NP, 'x: F64["N K"], device: torch.device = None', "x / x.max(axis=0)", True, True),
    (_NP, 'x: I32["N K"], device: torch.device = None', "np.sqrt(x)", True, True),
    (_NP, 'x: I32["N K"], key: jax.Array = None', "x / 2", True, True),
    (_NP, 'x: F32["N K"], model: torch.nn.Module = None', "np.argmax(x, axis=1)", True, True),
    (_JAX, 'x: F32["N K"]', "np.full((x.shape[0], 3), 0.5)", True, True),
    (_JAX, 'x: I32["N K"]', "np.sqrt(x)", True, True),
    (_JAX, 'x: I32["N K"]', "np.clip(x, 0.5, 2)", True, True),
    (_JAX, 'x: I32["N K"]', "np.divide(x, 2)", True, True),
    (_MLX, 'x: F32["N K"]', "np.sqrt(x.shape[1] + 1) * x", False, True),
    (_MLX, 'x: F32["N K"]', "x * np.sqrt(x.shape[1])", True, True),
    # The conditions of the reductions.
    (_TORCH, 'x: F32["N K"]', "x.amax(dim=(0, 1))", True, True),
    (_TORCH, 'x: F32["N K"]', "torch.amin(x, dim=(-2, -1), keepdim=True)", True, True),
    (_NP, 'x: F64["N K"]', "x - np.nanquantile(x, 0.5, axis=0)", True, True),
    (_NP, 'x: F64["N K"]', "np.nanpercentile(x, 50, axis=0)", True, True),
    (_JAX, 'x: F32["N K"]', "jnp.nanmedian(x, axis=0)", True, True),
    (_NP, 'x: F32["N K"]', "np.average(x, axis=0)", True, True),
    (_NP, 'x: F32["N K"]', "np.average(x, axis=0, weights=np.ones(x.shape[0]))", True, True),
    (_NP, 'x: F32["N K"]', "np.quantile(x, 1 - np.exp(-1.0), axis=0)", True, True),
    # Axes and shapes.
    (_TORCH, 'x: F32["N K 2"]', "x.flatten(1)", True, True),
    (_TORCH, 'x: F32["N K 2"]', "torch.flatten(x, start_dim=1)", True, True),
    (_TORCH, 'x: F32["N K 2"]', "x.permute(dims=(0, 2, 1))", True, True),
    (_TORCH, 'x: F32["N K 2"]', "x.transpose(dim0=1, dim1=2)", True, True),
    (_TORCH, 'x: F32["N K 2"]', "x.reshape(shape=(x.shape[0], -1))", True, True),
    (_TORCH, 'x: F32["N K 2"]', "x.view(size=(-1, 1))", True, True),
    (_TORCH, 'x: F32["N K 2"]', "x.view(dtype=torch.int32)", False, False),
    (_NP, 'x: F64["N K"], axis: int | None = None', "np.sort(x, axis=axis)", False, False),
    (_JAX, 'x: F32["N K"]', "jax.random.truncated_normal(jax.random.key(0), -2, 2, x.shape)", True, True),
    # Types and numbers.
    (_TORCH, 'x: I32["N K"]', "torch.where(x > 0, x, x.sum().to(torch.int32))", True, True),
    (_TORCH, 'x: F32["N K"], y: F64["N"]', "torch.where(torch.isnan(x), y.mean(), x)", True, True),
    (_JAX, 'x: F32["N K"]', "x * jnp.sqrt(2.0)", True, True),
    (_JAX, 'x: F32["N K"]', "x / jnp.sqrt(x.shape[1])", True, True),
    (_TORCH, 'x: F32["N K"]', "x / torch.tensor(2.0)", True, True),
    (_TORCH, 'x: F32["N K"]', "torch.maximum(x, torch.tensor(0.0, dtype=x.dtype))", False, True),
    (_JAX, 'x: F32["N K"]', "jnp.maximum(x, jnp.asarray(0.0, dtype=x.dtype))", False, True),
    (_NP, 'x: F32["N K"]', "n, k = x.shape[:2]\nreturn x * k", True, True),
    (_NP, 'x: F32["N K"]', "m = max(x.max(), 1e-8)\nreturn x / m", True, True),
    (_NP, 'x: F64["N K"]', "with contextlib.suppress(ValueError):\n    return x + x.T\nreturn None", False, False),
    (_NP, 'x: F64["N"]', "t = np.zeros(()) * 2\nt += x\nreturn t", True, True),
    (_NP, 'x: F64["N"]', "t = -np.zeros(())\nt += x\nreturn t", True, True),
    (_NP, 'x: F64["N"], y: F64[""]', "t = y * 2\nt += x\nreturn t", True, True),
]


@pytest.mark.parametrize("head, params, body, annotated, complete", _FUNCTIONS)
def test_functions_in_their_library(head: str, params: str, body: str, annotated: bool, complete: bool) -> None:
    for module in ("torch", "jax", "mlx.core"):
        if module.split(".")[0] in head:
            pytest.importorskip(module)
    lines = body if "\n" in body else f"return {body}"
    src = f"{head}\ndef f({params}):\n" + "\n".join("    " + line for line in lines.split("\n")) + "\n"
    found = next(fn for fn in infer_source(src).functions if fn.name == "f")
    guard = guard_for_source(src, "f")
    assert guard is not None
    assert (found.returns is not None, guard.complete) == (annotated, complete)
    scope: dict[str, Any] = {}
    exec(src, scope)
    types = {"F32": np.float32, "F64": np.float64, "I32": np.int32}
    arrays = re.findall(r'(F32|F64|I32)\["([^"]*)"\]', params)
    make = scope["torch"].asarray if head is _TORCH else scope["jnp"].asarray if head is _JAX else (
        scope["mx"].array if head is _MLX else np.asarray
    )
    ran = 0
    for sizes in ({"N": 2, "K": 3}, {"N": 0, "K": 3}, {"N": 2, "K": 0}, {"N": 1, "K": 1}):
        shapes = [tuple(sizes[size] if size in sizes else int(size) for size in dims.split()) for _, dims in arrays]
        try:
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out = scope["f"](*(make(np.ones(shape, types[kind])) for (kind, _), shape in zip(arrays, shapes)))
        except (ValueError, IndexError, RuntimeError, ZeroDivisionError):
            continue
        ran += 1
        assert not guard.complete or str(guard.guard.substitute(sizes)) != "False"
        if found.returns is not None:
            assert found.returns.head == ("Intp" if "argmax" in body else _head_of(out))
            assert tuple(out.shape) == tuple(eval(size, {}, sizes) for size in found.returns.dims if size != "int") or (
                "int" in found.returns.dims and len(out.shape) == len(found.returns.dims)
            )
    assert ran


def test_layers_that_keep_their_sizes() -> None:
    for line in (
        "self.fc.weight.requires_grad = False", "self.fc.bias.data[:] = 0", "self.fc.weight.data *= 0.1",
        "self.fc.bias = None",
    ):
        src = (
            "import torch.nn as nn\nfrom numty.torch import F32\n\nclass Net(nn.Module):\n    def __init__(self):\n"
            f"        super().__init__()\n        self.fc = nn.Linear(4, 8)\n        {line}\n\n"
            '    def forward(self, x: F32["N 4"]):\n        return self.fc(x)\n'
        )
        found = next(fn for fn in infer_source(src).functions if fn.name.endswith("forward"))
        assert found.returns is not None and found.returns.dims == ("N", "8"), line


@pytest.mark.parametrize("before, param, first", [
    ("from typing import Union\nNumber = Union[float, np.ndarray]", "s: Number", "pass"),
    ("from typing import Union", 's: Union[float, "np.ndarray"]', "pass"),
    ("", "s", "assert isinstance(s, np.ndarray)"),
    ("", "s", "t = np.concatenate([s, s])"),
])
def test_parameters_that_can_be_arrays(before: str, param: str, first: str) -> None:
    header = f"import numpy as np\nfrom numty import F64\n{before}\n\n"
    src = f'{header}def f(x: F64["K"], {param}):\n    {first}\n    return x * s\n'
    assert next(fn for fn in infer_source(src).functions if fn.name == "f").returns is None
    guard = guard_for_source(src, "f")
    assert guard is not None and not guard.complete

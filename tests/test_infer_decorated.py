"""numty_infer: functions that a decorator wraps, and the stubs of names that a module binds more than once."""
from __future__ import annotations

import ast
import subprocess
import sys
import time
from pathlib import Path

import pytest

from numty_infer import infer_source
from numty_infer._stubs import SourceModule

from tests.test_static import run_mypy

_BODY = "    n, d = x.shape\n    return x * 2.0\n"
_HEAD = "import functools\nimport jax\nimport numpy as np\n\n\n"


def _annotated(src: str) -> bool:
    return 'x: F64["n d"]' in infer_source(_HEAD + src, default_dtype="F64").source_out


@pytest.mark.parametrize("inner", [
    "    @functools.wraps(fn)\n    def inner(x, *args, **kwargs):\n        assert x.ndim == 2\n"
    "        return fn(x, *args, **kwargs)\n    return inner\n",
    "    def inner(*args):\n        return fn(*args)\n    return inner\n",
    "    def inner(x):\n        return fn(x)\n    return inner\n",
    "    fast = jax.jit(fn)\n    def inner(*args):\n        return fast(*args)\n    return inner\n",
    "    return jax.jit(fn)\n",
    "    return lambda *a, **k: fn(*a, **k)\n",
    "    same = functools.partial(fn)\n    return same\n",
    "    def inner(x):\n        return fn(x=x)\n    return inner\n",
    "    return fn\n",
])
def test_a_decorator_that_passes_the_arguments_on(inner: str) -> None:
    assert _annotated(f"def deco(fn):\n{inner}\n\n@deco\ndef f(x):\n{_BODY}")


@pytest.mark.parametrize("inner", [
    "    def inner(*args):\n        return np.stack([fn(*row) for row in zip(*args)])\n    return inner\n",
    "    def inner(x, *args):\n        x = np.atleast_2d(x)\n        return fn(x, *args)\n    return inner\n",
    "    def inner(x, *args):\n        return fn(np.atleast_2d(x), *args)\n    return inner\n",
    "    fast = jax.vmap(fn)\n    def inner(*args):\n        return fast(*args)\n    return inner\n",
    "    return lambda x: fn(x[0])\n",
    "    return functools.partial(fn, np.ones(3))\n",
    "    def inner(*args):\n        print(*args)\n        return fn(args[0][0])\n    return inner\n",
])
def test_a_decorator_that_gives_other_arguments(inner: str) -> None:
    assert not _annotated(f"def deco(fn):\n{inner}\n\n@deco\ndef f(x):\n{_BODY}")


def test_a_name_that_is_mapped_and_compiled() -> None:
    assert _annotated(f"def f(x):\n{_BODY}\n\nf = jax.jit(f)\n")
    assert not _annotated(f"def f(x):\n{_BODY}\n\nf = jax.jit(jax.vmap(f))\n")


def _stubs(tmp_path: Path, source: str) -> str:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "shapes.py").write_text(source)
    made = subprocess.run(
        [sys.executable, "-m", "numty_infer", str(tmp_path / "src"), "--default-dtype", "F64",
         "--stubs", str(tmp_path / "stubs"), "--no-harvest"],
        capture_output=True, text=True,
    )
    assert made.returncode == 0, made.stderr
    return (tmp_path / "stubs" / "shapes.pyi").read_text()


@pytest.mark.parametrize("before", ["step = None\n", "step, k = 1, 2\n", "for step in range(3):\n    pass\n"])
def test_the_stub_of_a_name_bound_before_its_function(before: str, tmp_path: Path) -> None:
    assert 'def step(x: F64["n d"]) -> F64["n d"]: ...' in _stubs(tmp_path, f"{before}\n\ndef step(x):\n{_BODY}")


def test_the_stub_of_a_dataclass_takes_a_pattern_by_position(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stubs(tmp_path, (
        "from dataclasses import dataclass\n\n\n@dataclass\nclass Point:\n    x: float\n    y: float\n\n\n"
        f"def area(x):\n{_BODY}"
    ))
    app = tmp_path / "app.py"
    app.write_text(
        "from shapes import Point\n\n\ndef show(p: Point) -> str:\n    match p:\n"
        "        case Point(0.0, y):\n            return f'{y}'\n    return ''\n"
    )
    monkeypatch.setenv("MYPYPATH", str(tmp_path / "stubs"))
    checked = run_mypy(app)
    assert checked.returncode == 0, checked.stdout


def test_star_imports_of_star_imports() -> None:
    modules: dict[str, SourceModule] = {}
    for i in range(30):
        text = "".join(f"from m{j} import *\n" for j in range(30) if j != i) + f"v{i} = 1\n_p{i} = 1\n"
        modules[f"m{i}"] = SourceModule(ast.parse(text), f"m{i}", False, modules)
    start = time.perf_counter()
    assert all(module.exported() == {f"v{i}" for i in range(30)} for module in modules.values())
    assert time.perf_counter() - start < 5

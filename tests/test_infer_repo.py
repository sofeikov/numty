"""Tests for whole-repo annotation inference (Slice 2, Part of #27).

Exercises passive cross-file call-site harvesting (NUMTY_INFER_EXPORT),
multi-round fixed-point convergence across modules, callee-chain inlining,
`--refine`, `--stubs`, and per-function `--rollback`.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from numty_infer import infer_repo, infer_source, main, render_stub

ROOT = Path(__file__).resolve().parent.parent


def _write_tree(root: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


# ---------------------------------------------------------------------------
# Multi-file fixed-point inference & cross-file harvesting
# ---------------------------------------------------------------------------

def test_three_file_multi_round_infers_f32_without_default_dtype(tmp_path: Path) -> None:
    _write_tree(
        tmp_path,
        {
            "layers.py": (
                "import numpy as np\n\n"
                "def linear(x, w, b):\n"
                "    return x @ w + b\n"
            ),
            "model.py": (
                "import numpy as np\n"
                "from layers import linear\n\n"
                "def mlp(x, w1, b1, w2, b2):\n"
                "    h = np.maximum(0.0, linear(x, w1, b1))\n"
                "    return linear(h, w2, b2)\n"
            ),
            "train.py": (
                "import numpy as np\n"
                "from model import mlp\n\n"
                "def run():\n"
                "    x = np.zeros((16, 4), dtype=np.float32)\n"
                "    w1 = np.zeros((4, 8), dtype=np.float32)\n"
                "    b1 = np.zeros(8, dtype=np.float32)\n"
                "    w2 = np.zeros((8, 2), dtype=np.float32)\n"
                "    b2 = np.zeros(2, dtype=np.float32)\n"
                "    return mlp(x, w1, b1, w2, b2)\n"
            ),
        },
    )

    res = infer_repo([tmp_path], verify=True)
    assert res.verified is True, [d.raw for d in res.verify_diagnostics]
    assert res.rounds >= 2

    layers_out = res.files[(tmp_path / "layers.py").resolve()].source_out
    model_out = res.files[(tmp_path / "model.py").resolve()].source_out
    assert 'def linear(x: F32["n m"], w: F32["m k"], b: F32[k]) -> F32["n k"]:' in layers_out
    assert (
        'def mlp(x: F32["n m"], w1: F32["m k"], b1: F32[k], w2: F32["k p"], b2: F32[p]) -> F32["n p"]:'
        in model_out
    )


def test_cross_file_seeded_bug_caught_by_verify(tmp_path: Path) -> None:
    _write_tree(
        tmp_path,
        {
            "layers.py": (
                "import numpy as np\n\n"
                "def linear(x, w, b):\n"
                "    return x @ w + b\n"
            ),
            "caller.py": (
                "import numpy as np\n"
                "from layers import linear\n\n"
                "def run():\n"
                "    x = np.zeros((32, 784))\n"
                "    w_bad = np.zeros((10, 784))  # transposed!\n"
                "    b = np.zeros(10)\n"
                "    return linear(x, w_bad, b)\n"
            ),
        },
    )

    res = infer_repo([tmp_path], verify=True)
    assert res.verified is False
    msgs = [d.raw for d in res.verify_diagnostics]
    assert any("numty-callsite" in m and "caller.py" in m for m in msgs), msgs


def test_cross_file_mixed_float_callsites_widen_to_floating(tmp_path: Path) -> None:
    _write_tree(
        tmp_path,
        {
            "ops.py": (
                "import numpy as np\n\n"
                "def normalize(x):\n"
                "    return x - x.mean(axis=-1, keepdims=True)\n"
            ),
            "a.py": (
                "import numpy as np\n"
                "from ops import normalize\n"
                "u = normalize(np.zeros((4, 8), dtype=np.float32))\n"
            ),
            "b.py": (
                "import numpy as np\n"
                "from ops import normalize\n"
                "v = normalize(np.zeros((4, 8), dtype=np.float64))\n"
            ),
        },
    )

    res = infer_repo([tmp_path], verify=True)
    assert res.verified is True, [d.raw for d in res.verify_diagnostics]
    ops_out = res.files[(tmp_path / "ops.py").resolve()].source_out
    assert 'def normalize(x: Floating["n m"]) -> Floating["n m"]:' in ops_out


def test_per_function_rollback_keeps_good_and_reports_suspect(tmp_path: Path) -> None:
    _write_tree(
        tmp_path,
        {
            "lib.py": (
                "import numpy as np\n\n"
                "def good_proj(x, w):\n"
                "    return x @ w\n\n"
                "def buggy_proj(x, w):\n"
                "    return x @ w\n"
            ),
            "app.py": (
                "import numpy as np\n"
                "from lib import good_proj, buggy_proj\n\n"
                "ok = good_proj(np.zeros((8, 4)), np.zeros((4, 3)))\n"
                "bad = buggy_proj(np.zeros((8, 4)), np.zeros((3, 4)))\n"
            ),
        },
    )

    res = infer_repo([tmp_path], verify=True, rollback=True)
    assert res.verified is True, [d.raw for d in res.verify_diagnostics]
    assert len(res.rolled_back) == 1
    assert res.rolled_back[0].qualname == "buggy_proj"
    assert any("numty-callsite" in d for d in res.rolled_back[0].diagnostics)

    lib_out = res.files[(tmp_path / "lib.py").resolve()].source_out
    # `good_proj` stays annotated; `buggy_proj` was cleanly rolled back.
    assert 'def good_proj(x: F64["n m"], w: F64["m k"]) -> F64["n k"]:' in lib_out
    assert "def buggy_proj(x, w):" in lib_out


def test_preexisting_mypy_error_does_not_fail_verify(tmp_path: Path) -> None:
    _write_tree(
        tmp_path,
        {
            "math_ops.py": (
                "import numpy as np\n\n"
                "def add_bias(x, b):\n"
                "    return x + b\n"
            ),
            "legacy.py": (
                "import numpy as np\n"
                "from math_ops import add_bias\n"
                "out = add_bias(np.zeros((4, 8)), np.zeros(8))\n"
                'unrelated: int = "not an int"\n'
            ),
        },
    )

    res = infer_repo([tmp_path], verify=True)
    assert res.verified is True, [d.raw for d in res.verify_diagnostics]


# ---------------------------------------------------------------------------
# --refine: upgrade bare unshaped array annotations
# ---------------------------------------------------------------------------

def test_refine_upgrades_bare_ndarray_and_preserves_shaped() -> None:
    src = (
        "from typing import Any\n"
        "import numpy as np\n"
        "import numpy.typing as npt\n"
        "from numty import F32\n\n"
        "def proj(x: np.ndarray, w: npt.NDArray[np.float32], b: np.ndarray[Any, Any]) -> np.ndarray:\n"
        "    batch, inp = x.shape\n"
        "    _, hid = w.shape\n"
        "    (c,) = b.shape\n"
        "    return x @ w + b\n\n"
        'def keep_me(a: F32["n m"]) -> F32["m n"]:\n'
        "    return a.T\n"
    )
    # Without --refine: nothing changes.
    plain = infer_source(src, default_dtype="F32", refine=False)
    assert plain.diff == ""

    # With --refine: bare annotations upgrade; already-shaped `keep_me` untouched.
    refined = infer_source(src, default_dtype="F32", refine=True)
    assert (
        'def proj(x: F32["batch inp"], w: F32["inp hid"], b: F32[hid]) -> F32["batch hid"]:'
        in refined.source_out
    )
    assert 'def keep_me(a: F32["n m"]) -> F32["m n"]:' in refined.source_out


# ---------------------------------------------------------------------------
# --stubs: generate .pyi stubs & verify callers against stubs alone
# ---------------------------------------------------------------------------

def test_render_stub_and_mypy_checks_caller_against_stubs(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    stub_dir = tmp_path / "stubs"
    _write_tree(
        src_dir,
        {
            "pkg/__init__.py": "",
            "pkg/layers.py": (
                "import numpy as np\n\n"
                "def linear(x, w, b):\n"
                "    return x @ w + b\n"
            ),
            "pkg/driver.py": (
                "import numpy as np\n"
                "from pkg.layers import linear\n\n"
                "y = linear(np.zeros((8, 4)), np.zeros((4, 3)), np.zeros(3))\n"
            ),
        },
    )

    rc = main(["numty_infer", "--stubs", str(stub_dir), str(src_dir)])
    assert rc == 0

    # Original .py file stays untouched; .pyi stub is generated at matching relative path.
    orig_layers = (src_dir / "pkg/layers.py").read_text(encoding="utf-8")
    assert "def linear(x, w, b):" in orig_layers
    stub_file = stub_dir / "pkg/layers.pyi"
    assert stub_file.exists()
    stub_text = stub_file.read_text(encoding="utf-8")
    assert 'def linear(x: F64["n m"], w: F64["m k"], b: F64[k]) -> F64["n k"]: ...' in stub_text

    # Run mypy on a buggy caller using ONLY the generated stub directory on MYPYPATH!
    bad_caller = tmp_path / "check_stub.py"
    bad_caller.write_text(
        "import numpy as np\n"
        "from pkg.layers import linear\n\n"
        "linear(np.zeros((8, 4)), np.zeros((3, 4)), np.zeros(3))\n",
        encoding="utf-8",
    )
    cfg = tmp_path / "mypy.ini"
    cfg.write_text("[mypy]\nplugins = numty_plugin\nallow_redefinition = True\n", encoding="utf-8")
    env = dict(os.environ)
    env["MYPYPATH"] = str(stub_dir)
    env.pop("NUMTY_DEBUG", None)
    proc = subprocess.run(
        [
            sys.executable, "-m", "mypy",
            "--config-file", str(cfg),
            "--cache-dir", str(tmp_path / "cache"),
            "--namespace-packages",
            "--explicit-package-bases",
            str(bad_caller),
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 1
    assert "numty-callsite" in proc.stdout


_LIBRARY = {
    "layers.py": (
        "from __future__ import annotations\nimport numpy as np\nfrom dataclasses import dataclass\n\n"
        "SCALE = 3\n\n"
        "@dataclass\nclass Config:\n    width: int\n\n"
        "class Tall(Exception):\n    pass\n\n"
        "def linear(x, w):\n    n, m = x.shape\n    m, k = w.shape\n    return x @ w\n\n"
        "def configured(x, c: Config | None = None, w=None):\n    n, m = x.shape\n    return x.T\n\n"
        "class Block:\n    def __init__(self, gain):\n        self.gain = gain\n"
        "    def turn(self, x):\n        n, m = x.shape\n        return x.T\n"
        "    def name(self):\n        return 'block'\n\n"
        "@np.vectorize\ndef each(x):\n    n, m = x.shape\n    return x.T\n"
    ),
    "pkg/__init__.py": "from .inner import turned\nfrom pkg import util\nVERSION = '1'\n",
    "pkg/util.py": "def tool():\n    return 3\n",
    "pkg/inner.py": "import numpy as np\n\ndef turned(x):\n    n, m = x.shape\n    return np.transpose(x)\n",
}
_CALLER = """import numpy as np
from layers import SCALE, Block, Config, Tall, configured, each, linear
from pkg import VERSION, turned, util
from pkg.util import tool

def use(c: Config) -> int:
    reveal_type(configured(np.zeros((3, 4)), c))
    return c.width + SCALE + tool() + util.tool() + len(VERSION)

use(Config(width=3))
block = Block(2.0)
block.gain = 3.0
print(block.gain, block.name())
reveal_type(block.turn(np.zeros((3, 4))))
reveal_type(turned(np.zeros((3, 4))))
print(each.pyfunc(np.zeros((3, 4, 5))[0]))
try:
    pass
except Tall:
    pass
"""


def test_documented_stub_command(tmp_path: Path) -> None:
    """The stubs give the callers the shapes, and every other name of the modules."""
    _write_tree(tmp_path / "src", _LIBRARY)
    run = [sys.executable, "-m"]
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    infer = [*run, "numty_infer", "src/", "--stubs", "stubs/", "--default-dtype", "F64", "--no-harvest"]
    subprocess.run(infer, cwd=tmp_path, env=env, check=True)
    (tmp_path / "mypy.ini").write_text("[mypy]\nplugins = numty_plugin\n")

    def check(caller: str, *flags: str) -> str:
        (tmp_path / "app.py").write_text(caller)
        path = os.pathsep.join(["stubs", "src"])
        return subprocess.run(
            [*run, "mypy", *flags, "app.py"],
            cwd=tmp_path, env={**env, "MYPYPATH": path}, capture_output=True, text=True,
        ).stdout

    out = check(_CALLER)
    assert "Success" in out, out
    assert out.count("ndarray[tuple[Literal[4], Literal[3]]") == 3, out
    assert "cannot subclass" not in check(_CALLER, "--strict")

    wrong = "import numpy as np\nfrom layers import linear\nlinear(np.zeros((3, 4)), np.zeros((5, 6)))\n"
    out = check(wrong)
    assert "call-site shape conflict for 'm': 4 (argument 'x', axis 1) vs 5 (argument 'w', axis 0)" in out, out
    for program, ok in ((_CALLER.replace("reveal_type", "print"), True), (wrong, False)):
        (tmp_path / "app.py").write_text(program)
        ran = subprocess.run(
            [sys.executable, "app.py"], cwd=tmp_path, capture_output=True, text=True,
            env={**env, "PYTHONPATH": str(tmp_path / "src")},
        )
        assert (ran.returncode == 0) == ok, ran.stderr
    # The guide says so: a name that the stub does not state comes from its `__getattr__`.
    assert "Success" in check("from layers import SCALES\n")
    guide = (ROOT / "docs/guide/infer.md").read_text(encoding="utf-8")
    assert "python -m numty_infer src/ --stubs stubs/\nMYPYPATH=stubs:src mypy app.py\n" in guide


_KINDS = {
    "pk/__init__.py": (
        "from .layers import relu as activation\nfrom .layers import *\nfrom . import base as foundation\n"
        "from math import *\n"
    ),
    "pk/base.py": (
        "import enum\n\nclass Meta(type):\n    def __iter__(cls):\n        return iter([1, 2])\n\n"
        "class Base(metaclass=Meta):\n    pass\n\n"
        "class Named(enum.Enum):\n    def low(self):\n        return self.name.lower()\n"
    ),
    "pk/layers.py": (
        "import enum\nimport functools\nfrom dataclasses import dataclass\n"
        "from typing import Callable, Generic, NamedTuple, ParamSpec, TypedDict, TypeVar\n"
        "import numpy as np\nfrom numpy.typing import NDArray\nfrom .base import Base, Named\n\n"
        "T = TypeVar('T')\nP = ParamSpec('P')\nSCALE = 3\n\n"
        "def relu(x):\n    n, d = x.shape\n    return np.maximum(x, 0)\n\n"
        "def turned(x, y: NDArray | None = None):\n    n, d = x.shape\n    return x.T\n\n"
        "@functools.lru_cache\ndef cached(x):\n    n, d = x.shape\n    return x.T\n\n"
        "class Model:\n    def predict(self, x):\n        n, d = x.shape\n        return x.sum(axis=1)\n\n"
        "class Same(Model):\n    def predict(self, x):\n        n, d = x.shape\n        return x.mean(axis=1)\n\n"
        "class Other(Model):\n    def predict(self, x):\n        a, b = x.shape\n        return x.T\n\n"
        "class Buffer(Generic[T]):\n    def __init__(self, item: T):\n        self.item = item\n"
        "    def center(self, x):\n        n, d = x.shape\n        return x - x.mean(axis=0)\n\n"
        "class Mode(enum.Enum):\n    TRAIN = 1\n    TEST = enum.auto()\n"
        "    def turn(self, x):\n        n, d = x.shape\n        return x.T\n"
        "    def label(self):\n        return self.name.lower()\n\n"
        "class Plain(Named):\n    A = 1\n\n"
        "class Child(Base):\n    def turn(self, x):\n        n, d = x.shape\n        return x.T\n\n"
        "class Point(NamedTuple):\n    x: int\n    y: int = 2\n\n"
        "class Row(TypedDict, total=False):\n    a: int\n\n"
        "@dataclass\nclass Config:\n    width: int\n"
        "    def turn(self, x):\n        n, d = x.shape\n        return x.T\n\n"
        "class Scaled:\n    def __init__(self, w, name='s'):\n        self.w = w\n        self.n, self.d = w.shape\n"
        "    def __rmul__(self, other):\n        return self\n\n"
        "class Field:\n    def __get__(self, owner, kind=None):\n        return 3\n"
        "    def __init_subclass__(cls, tag=1):\n        pass\n"
    ),
}
_RIGHT_CALLERS = {
    "named.py": (
        "import dataclasses\nimport numpy as np\nfrom typing import Callable, Literal\n"
        "from pk import SCALE, activation, foundation, pi\n"
        "from pk.layers import Buffer, Child, Config, Field, Mode, Model, NDArray, Other, P, Plain, Point, Row\n"
        "from pk.layers import Same, Scaled, T, cached\n\n"
        "x = np.ones((4, 3))\n"
        "reveal_type((Same().predict(x), Other().predict(x), activation(x), Mode.TRAIN.turn(x), Config(3).turn(x)))\n"
        "buf: Buffer[int] = Buffer[int](3)\nbuf.center(x)\n"
        "print([m.name for m in Mode], Mode['TRAIN'], Mode(1), Mode.TEST.label().upper(), Plain.A.low())\n"
        "print([i + 1 for i in Child], Child().turn(x), foundation.Meta, SCALE + pi)\n"
        "def run(mode: Literal[Mode.TRAIN], plain: Literal[Plain.A]) -> None: ...\n"
        "run(Mode.TRAIN, Plain.A)\n"
        "def number(mode: Mode) -> int:\n    match mode:\n        case Mode.TRAIN:\n            return 1\n"
        "        case Mode.TEST:\n            return 2\n"
        "def first(p: Point) -> int:\n    match p:\n        case Point(a, b):\n            return a\n"
        "class More(Row):\n    b: int\n"
        "row: More = {'a': 1, 'b': 2}\n"
        "print(number(Mode.TEST), first(Point(1)), row)\n"
        "print(cached.cache_info())\ncached.cache_clear()\n"
        "def same(f: Callable[P, T]) -> Callable[P, T]:\n    return f\n"
        "print(same(number)(Mode.TRAIN), (2.0 * Scaled(x)).w)\n"
        "print(dataclasses.replace(Config(width=3), width=4).width)\n"
        "class User(Field, tag=2):\n    field = Field()\n"
        "print(User().field + 1, [m().predict(x) for m in (Model, Same)])\n"
        "z: NDArray[np.float64] = x\n"
    ),
    "star.py": (
        "import numpy as np\nimport enum\nfrom typing import Literal\nfrom pk.layers import *\n\n"
        "def run(mode: Literal[Mode.TRAIN]) -> None: ...\n"
        "def same(f: Callable[P, T]) -> Callable[P, T]:\n    return f\n"
        "same(run)(Mode.TRAIN)\nprint(relu(np.ones((4, 3))) + SCALE)\n"
    ),
    "again.py": (
        "from pk import *\nimport numpy as np\nprint(sqrt(pi) * SCALE, activation(np.ones((4, 3))), Mode.TRAIN)\n"
    ),
}


def test_stubs_give_no_error_for_right_callers(tmp_path: Path) -> None:
    """A stub says no more of a class or a name than it knows, whatever kind it is."""
    _write_tree(tmp_path / "src", _KINDS)
    _write_tree(tmp_path, {
        **_RIGHT_CALLERS, "mypy.ini": "[mypy]\nplugins = numty_plugin\n",
        "wrong.py": (
            "import numpy as np\nfrom pk import activation\nfrom pk.layers import Mode, Same, Scaled\n\n"
            "Same().predict(np.ones(3))\nMode.TRAIN.turn(np.ones(3))\nactivation(np.ones(3))\nScaled(np.ones(3))\n"
        ),
    })
    rc = main(["numty_infer", str(tmp_path / "src"), "--stubs", str(tmp_path / "stubs"), "--default-dtype", "F64",
               "--no-harvest"])
    assert rc == 0

    def check(*names: str) -> str:
        return subprocess.run(
            [sys.executable, "-m", "mypy", *names], cwd=tmp_path, capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": str(ROOT), "MYPYPATH": os.pathsep.join(["stubs", "src"])},
        ).stdout

    out = check(*_RIGHT_CALLERS)
    assert "Success" in out, out
    turned, rows = "tuple[Literal[3], Literal[4]]", "ndarray[tuple[Literal[4]], numpy.dtype[numpy.float64]]"
    assert out.count(turned) == 3 and rows in out, out
    out = check("wrong.py")
    assert [f"wrong.py:{line}: error" in out for line in (5, 6, 7, 8)] == [True] * 4, out
    # Without the header, mypy finds only what the header is there for.
    for stub in (tmp_path / "stubs").rglob("*.pyi"):
        text = stub.read_text(encoding="utf-8")
        assert text.startswith("# mypy: ignore-errors\n")
        stub.write_text(text.partition("\n")[2], encoding="utf-8")
    errors = [line for line in check(*_RIGHT_CALLERS).splitlines() if ": error: " in line]
    assert all("[override]" in line or 'Module "math" has no attribute "__all__"' in line for line in errors), errors
    for name, text in _RIGHT_CALLERS.items():
        (tmp_path / name).write_text(text.replace("reveal_type", "print"), encoding="utf-8")
        ran = subprocess.run(
            [sys.executable, name], cwd=tmp_path, capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": str(tmp_path / "src")},
        )
        assert ran.returncode == 0, ran.stderr


def test_stub_lists_the_names_of_a_star_import() -> None:
    src = (
        "import numpy as np\nimport os.path\nfrom shapes import *\nfrom shapes import f as g, h\n"
        "try:\n    import torch\nexcept ImportError:\n    torch = None\n"
        "_hidden = 1\nshown = 2\ngone = 3\ndel gone\n\ndef f(x, y: np.ndarray):\n    n, m = x.shape\n    return x.T\n"
    )

    def stub_of(text: str) -> str:
        return render_stub(text, infer_source(text, default_dtype="F64").functions)

    stub = stub_of(src)
    assert '\n__all__ += ["f", "g", "h", "np", "os", "shown", "torch"]\n' in stub, stub
    assert "import numpy as np\nimport os.path\nfrom shapes import f as g, h\nimport torch\nfrom shapes import *\n" in (
        stub
    )
    assert "\nshown: Any\n" in stub and "gone" not in stub and "_hidden" not in stub
    assert stub.endswith("def __getattr__(name: str) -> Any: ...\n")
    # `__all__` in the source decides. What the stub needs for itself stays out of the star import, if it can.
    listed = stub_of("from os import sep\n" + src.replace("y: np.ndarray", "y: sep") + "\n__all__ = ['f', '_hidden']\n")
    assert '\n__all__ = ["_hidden", "f"]\n' in listed and "from os import sep as sep\n" in listed, listed
    # A stub with nothing to say would only hide the types of the source.
    assert stub_of("import functools\n\n@functools.lru_cache\ndef f(x):\n    n, m = x.shape\n    return x.T\n") == ""


def test_stub_keeps_the_attributes_of_a_jitted_function(tmp_path: Path) -> None:
    pytest.importorskip("jax")
    body = "(x, k=2):\n    n, m = x.shape\n    return jnp.transpose(x)\n\n"
    src = (
        "from functools import partial\nimport jax\nimport jax.numpy as jnp\nimport numpy as np\n\n"
        f"@jax.jit\ndef step{body}@partial(jax.jit, static_argnames='k')\ndef fixed{body}"
        f"def late{body}late = jax.jit(late, static_argnames='k')\n\n@jax.custom_vjp\ndef clip(x):\n    return x * 1\n"
    )
    app = (
        "import jax.numpy as jnp\nfrom nets import clip, fixed, late, step\nx = jnp.ones((3, 4))\n"
        "reveal_type((step(x), fixed(x, k=3), late(x)))\n"
        "print(step.lower(x).compile(), fixed.lower(x, k=3), late.lower(x))\n"
        "clip.defvjp(lambda x: (clip(x), None), lambda r, g: (g,))\n"
    )
    _write_tree(tmp_path, {
        "stubs/nets.pyi": render_stub(src, infer_source(src, default_dtype="F32").functions),
        "mypy.ini": "[mypy]\nplugins = numty_plugin\n", "app.py": app, "wrong.py": app + "step(x[0])\nlate(x[0])\n",
        "run/nets.py": src, "run/app.py": app.replace("reveal_type", "print"),
    })
    env = {**os.environ, "PYTHONPATH": str(ROOT), "MYPYPATH": "stubs"}
    mypy = [sys.executable, "-m", "mypy"]
    outs = [
        subprocess.run([*mypy, name], cwd=tmp_path, capture_output=True, text=True, env=env).stdout
        for name in ("app.py", "wrong.py")
    ]
    assert "Success" in outs[0] and outs[0].count("Array[tuple[Literal[4], Literal[3]]") == 3, outs[0]
    assert "wrong.py:7: error" in outs[1] and "wrong.py:8: error" in outs[1], outs[1]
    subprocess.run([sys.executable, "app.py"], cwd=tmp_path / "run", check=True, capture_output=True)


def test_stub_calls_a_module_through_its_forward(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    src = (
        "import torch.nn as nn\n\nclass Net(nn.Module):\n    depth = 3\n    def __init__(self, k):\n"
        "        super().__init__()\n        self.fc = nn.Linear(4, 8)\n"
        "    def forward(self, x):\n        n, m = x.shape\n        return self.fc(x)\n"
    )
    _write_tree(tmp_path / "stubs", {"nets.pyi": render_stub(src, infer_source(src).functions)})
    _write_tree(tmp_path, {
        "mypy.ini": "[mypy]\nplugins = numty_plugin\n",
        "app.py": (
            "import torch\nfrom nets import Net\nnet = Net(3)\nprint(net.fc.weight, net.depth, net.train())\n"
            "reveal_type(net(torch.zeros(3, 4)))\nnet(torch.zeros(3, 5))\n"
        ),
    })
    out = subprocess.run(
        [sys.executable, "-m", "mypy", "app.py"], cwd=tmp_path, capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": str(ROOT), "MYPYPATH": "stubs"},
    ).stdout
    assert "Tensor[tuple[Literal[3], Literal[8]]" in out, out
    assert "Found 1 error" in out and "app.py:6: error" in out, out


def test_render_stub_for_class_method() -> None:
    src = (
        "import numpy as np\n\n"
        "class Block:\n"
        "    def forward(self, x, w):\n"
        "        b, d = x.shape\n"
        "        _, h = w.shape\n"
        "        return x @ w\n"
    )
    res = infer_source(src, default_dtype="F32")
    stub = render_stub(src, res.functions)
    assert "from numty import F32\n" in stub
    assert "class Block:\n" in stub
    assert '    def forward(self, x: F32["b d"], w: F32["d h"]) -> F32["b h"]: ...' in stub


# ---------------------------------------------------------------------------
# Real-world benchmark: stripped attention block across files
# ---------------------------------------------------------------------------

def test_stripped_attention_block_whole_repo_inference(tmp_path: Path) -> None:
    _write_tree(
        tmp_path,
        {
            "attention.py": (
                "import numpy as np\n\n"
                "def attention(q, k, v):\n"
                "    scores = q @ k.swapaxes(-1, -2)\n"
                "    scores = scores - scores.max(axis=-1, keepdims=True)\n"
                "    weights = np.exp(scores)\n"
                "    weights = weights / weights.sum(axis=-1, keepdims=True)\n"
                "    return weights @ v\n"
            ),
            "demo_run.py": (
                "import numpy as np\n"
                "from attention import attention\n\n"
                "q = np.zeros((2, 4, 16, 64), dtype=np.float32)\n"
                "k = np.zeros((2, 4, 16, 64), dtype=np.float32)\n"
                "v = np.zeros((2, 4, 16, 64), dtype=np.float32)\n"
                "out = attention(q, k, v)\n"
            ),
        },
    )

    res = infer_repo([tmp_path], verify=True)
    assert res.verified is True, [d.raw for d in res.verify_diagnostics]
    attn_out = res.files[(tmp_path / "attention.py").resolve()].source_out
    assert 'def attention(q: F32[' in attn_out
    assert ') -> F32[' in attn_out


# ---------------------------------------------------------------------------
# CLI multi-file & rollback integration
# ---------------------------------------------------------------------------

def test_cli_directory_rollback_and_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_tree(
        tmp_path,
        {
            "lib.py": (
                "import numpy as np\n\n"
                "def ok_fn(x, w):\n"
                "    return x @ w\n\n"
                "def bad_fn(x, w):\n"
                "    return x @ w\n"
            ),
            "main.py": (
                "import numpy as np\n"
                "from lib import ok_fn, bad_fn\n\n"
                "ok_fn(np.zeros((4, 8)), np.zeros((8, 2)))\n"
                "bad_fn(np.zeros((4, 8)), np.zeros((2, 8)))\n"
            ),
        },
    )

    rc = main(["numty_infer", "--in-place", "--verify", "--rollback", "--json", str(tmp_path)])
    assert rc == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["verified"] is True
    assert len(payload["rolled_back"]) == 1
    assert payload["rolled_back"][0]["qualname"] == "bad_fn"
    assert "rolled back bad_fn" in captured.err

    lib_text = (tmp_path / "lib.py").read_text(encoding="utf-8")
    assert 'def ok_fn(x: F64["n m"], w: F64["m k"]) -> F64["n k"]:' in lib_text
    assert "def bad_fn(x, w):" in lib_text


def test_cli_in_place_and_stubs_mutually_exclusive(tmp_path: Path) -> None:
    f = tmp_path / "a.py"
    f.write_text("import numpy as np\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main(["numty_infer", "--in-place", "--stubs", str(tmp_path / "stubs"), str(f)])
    assert exc.value.code == 2


_TAKES_NUMBERS = """import numpy as np

def scale(x, s):
    return x * s

def clip(x, lo, hi):
    n, m = x.shape
    return np.clip(x, lo, hi)

def column_means(x):
    return np.mean(x, axis=0, keepdims=True)

def only_numbers(x, s):
    return x * s

def optional(x, w=None):
    n, m = x.shape
    return x * 2

def turn(x):
    n, m = x.shape
    return x.T
"""
_CALLS_WITH_NUMBERS = """
half = 0.5
a = np.ones((8, 3))
scale(a, 2.0)
scale(a, np.ones((8, 3)))
clip(a, 0.0, half)
clip(a, np.zeros(3), np.ones(3))
column_means(a)
column_means([[1.0, 2.0]])
only_numbers(a, a.shape[0])
only_numbers(a, a.sum())
optional(a, None)
optional(a, np.ones(3))
turn(a)
"""


def _signatures(source: str) -> dict[str, str]:
    lines = [line.removeprefix("def ").rstrip(":") for line in source.splitlines() if line.startswith("def ")]
    return {line.partition("(")[0]: line.partition("(")[2] for line in lines}


@pytest.mark.parametrize("across_files", [True, False])
def test_a_parameter_that_a_call_gives_a_number(across_files: bool, tmp_path: Path) -> None:
    """It takes more than arrays, so it gets no annotation, and the function no return that a call can break."""
    if across_files:
        head = "import numpy as np\nfrom lib import clip, column_means, only_numbers, optional, scale, turn\n"
        _write_tree(tmp_path, {"lib.py": _TAKES_NUMBERS, "app.py": head + _CALLS_WITH_NUMBERS})
    else:
        _write_tree(tmp_path, {"lib.py": _TAKES_NUMBERS + _CALLS_WITH_NUMBERS})
    res = infer_repo([tmp_path], verify=True)
    assert res.verified is True, res.verify_diagnostics
    exec(_TAKES_NUMBERS + _CALLS_WITH_NUMBERS, {})
    found = _signatures(res.files[(tmp_path / "lib.py").resolve()].source_out)
    assert found["scale"] == 'x: F64["n m"], s)'
    assert found["clip"] == 'x: F64["n m"], lo, hi)'
    assert found["column_means"] == "x)"
    assert found["only_numbers"] == 'x: F64["n m"], s) -> F64["n m"]'
    assert found["optional"].startswith('x: F64["n m"], w: F64[') and found["optional"].endswith('-> F64["n m"]')
    assert found["turn"] == 'x: F64["n m"]) -> F64["m n"]'


@pytest.mark.parametrize("across_files", [True, False])
def test_a_number_for_a_parameter_that_must_be_an_array(across_files: bool, tmp_path: Path) -> None:
    """The body reads two sizes of `x`, so the call with a number is an error, and stays one."""
    lib = "import numpy as np\n\ndef turn(x):\n    n, m = x.shape\n    return x.T\n"
    calls = "turn(np.ones((8, 3)))\nturn(2.0)\n"
    if across_files:
        _write_tree(tmp_path, {"lib.py": lib, "app.py": f"import numpy as np\nfrom lib import turn\n{calls}"})
    else:
        _write_tree(tmp_path, {"lib.py": lib + calls})
    res = infer_repo([tmp_path], verify=True)
    assert 'def turn(x: F64["n m"]) -> F64["m n"]:' in res.files[(tmp_path / "lib.py").resolve()].source_out
    [error] = res.verify_diagnostics
    assert "[arg-type]" in error.raw and '"float"' in error.raw
    with pytest.raises(AttributeError):
        exec(lib + calls, {})


@pytest.mark.parametrize("before, decorator, after, annotated", [
    ("", "@jax.vmap", "", False),
    ("import functools\n", "@functools.partial(jax.vmap, in_axes=0)", "", False),
    ("", "", "one = jax.vmap(one)", False),
    ("def rows(f):\n    def run(x):\n        return jnp.array([f(r) for r in x])\n    return run", "@rows", "", False),
    ("", "@jax.jit", "", True),
    ("", "", "one = jax.jit(one)", True),
    ("def log(f):\n    def run(*args, **kw):\n        return f(*args, **kw)\n    return run\n", "@log", "", True),
    ("def keep(f):\n    return f\n", "@keep", "", True),
])
def test_a_function_that_gets_one_row_of_what_the_caller_gives(
    before: str, decorator: str, after: str, annotated: bool
) -> None:
    """`one` gets rows in its body and a matrix from its callers. No single signature says both."""
    src = (
        f"import jax\nimport jax.numpy as jnp\n{before}\n{decorator}\ndef one(x):\n"
        f"    (d,) = x.shape\n    return x * 2\n{after}\n"
    )
    res = infer_source(src, default_dtype="F32")
    assert ("def one(x: F32[d]) -> F32[d]:" in res.source_out) == annotated
    assert ("def one(x):" in res.source_out) != annotated
    [reason] = [fn.skipped_reason for fn in res.functions if fn.name == "one"]
    assert (reason is None) == annotated
    pytest.importorskip("jax")
    scope: dict[str, object] = {}
    exec(f"{src}\nout = one(jnp.ones({(4,) if annotated else (3, 4)})).shape", scope)
    assert scope["out"] == ((4,) if annotated else (3, 4))


def test_a_method_that_gets_one_row_of_what_the_caller_gives() -> None:
    src = (
        "import jax\n\nclass A:\n    @staticmethod\n    @jax.vmap\n    def one(x):\n        (d,) = x.shape\n"
        "        return x * 2\n\n    @staticmethod\n    def two(x):\n        (d,) = x.shape\n        return x * 2\n"
    )
    out = infer_source(src, default_dtype="F32").source_out
    assert "def one(x):" in out and "def two(x: F32[d]) -> F32[d]:" in out


def test_the_ranks_that_a_function_passes_on(tmp_path: Path) -> None:
    """`report` gives `unit` what it gets itself: arrays with one axis and with two. `run` gives `double` a matrix."""
    lib = (
        "import numpy as np\n\ndef unit(v):\n    return v / v.max()\n\ndef double(v):\n    return v * 2\n\n"
        "class Scaler:\n    def scale(self, v):\n        return v - v.min()\n\n"
        "    def run(self, v):\n        return self.scale(v)\n"
    )
    app = (
        "import numpy as np\nimport lib\nfrom lib import Scaler, double, unit as u\n\n"
        "def report(x):\n    return u(np.abs(x)) * 100\n\n"
        "def run(x):\n    return double(v=x)\n\n"
        "report(np.ones(4))\nreport(np.ones((5, 2)))\nu(np.ones((5, 2)))\nrun(np.ones((5, 2)))\n"
        "Scaler().run(np.ones(4))\nScaler().run(np.ones((5, 2)))\nScaler().scale(np.ones((5, 2)))\n"
    )
    _write_tree(tmp_path, {"lib.py": lib, "app.py": app})
    res = infer_repo([tmp_path], verify=True)
    assert res.verified is True, res.verify_diagnostics
    out = res.files[(tmp_path / "lib.py").resolve()].source_out
    assert "def unit(v):" in out and "def scale(self, v):" in out and "def run(self, v):" in out
    assert 'def double(v: F64["n m"]) -> F64["n m"]:' in out


@pytest.mark.parametrize("body, expected", [
    ("return f(x)", 'x: F64["n m"]) -> F64["n m"]'),
    ("return f((x - x.mean(axis=0)) / np.linalg.norm(x) * SCALE)", 'x: F64["n m"]) -> F64["n m"]'),
    ("x = np.asarray(x) * s\n    return f(x)", 'x: F64["n m"]) -> F64["n m"]'),
    # The rank that `f` gets is not known.
    ("return f(x[:, None] - x[:, None, :])", "x)"),
    ("return f(x * W)", "x)"),
    ("return f(np.clip(x, W, None))", "x)"),
    ("x = x * W\n    return f(x)", "x)"),
    ("x -= W[0]\n    return f(x)", "x)"),
])
def test_what_a_function_passes_on_without_mypy(body: str, expected: str) -> None:
    src = (
        "import numpy as np\n\nW = np.ones((2, 4, 3))\nSCALE = 2.0\n\ndef f(x):\n    return x * 2\n\n"
        f"def g(x, s: float):\n    {body}\n\ng(np.ones((4, 3)), 0.5)\n"
    )
    exec(src, {})
    assert f"def f({expected}:" in infer_source(src, default_dtype="F64").source_out


@pytest.mark.parametrize("value, returns", [
    # `z` is an array with axes that are not known.
    ("x @ w", False), ("x[:, None]", False), ("x * w.sum(axis=0)", False), ("np.array(rows)", False),
    ("np.tanh(x @ w)", False), ("(x @ w).T", False), ("h", False), ("load()[None]", False),
    # A number, or something that counts as one.
    ("x.sum()", True), ("x.shape[0]", True), ("2.0", True), ("x.max() / len(x)", True), ("cfg.scale", True),
])
@pytest.mark.parametrize("through", ["", "\ndef g(z, b):\n    return f(z, b)\n"])
def test_a_computed_array_is_no_number_for_the_function_that_gets_it(value: str, returns: bool, through: str) -> None:
    src = (
        "import types\nimport numpy as np\n\ndef load():\n    return np.ones(2)\n\n"
        f"def f(z, b):\n    return z + b\n{through}\n"
        f"def layer(x, w, b, rows, cfg):\n    h = x @ w\n    return {'g' if through else 'f'}({value}, b)\n\n"
        "cfg = types.SimpleNamespace(scale=2.0)\n"
        "out = layer(np.ones((2, 2)), np.ones((2, 2)), np.ones(2), [[1.0, 2.0]] * 3, cfg)\n"
    )
    scope: dict[str, Any] = {}
    exec(src, scope)
    assert (scope["out"].shape == (2,)) == returns
    assert f"def f(z, b: F64[n]){' -> F64[n]' if returns else ''}:" in infer_source(src).source_out


@pytest.mark.parametrize("body, head", [
    ("return f(x)", "U8"), ("x = x / 255\n    return f(x)", None), ("x = x.astype(np.float32)\n    return f(x)", None),
    ("if x.max() > 1:\n        x = x / 255\n    return f(x)", None), ("y = f(x)\n    x = x / 255\n    return y", "U8"),
])
def test_the_type_of_an_array_that_gets_another_value_before_it_is_passed_on(body: str, head: str | None) -> None:
    src = (
        f"import numpy as np\n\ndef f(x):\n    return x - x.min()\n\ndef g(x):\n    {body}\n\n"
        "g(np.zeros((4, 5), dtype=np.uint8))\n"
    )
    found = next(fn for fn in infer_source(src).functions if fn.name == "f").params
    assert (found["x"].head if found else None) == head

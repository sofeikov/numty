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
    assert 'Module "layers" has no attribute "SCALES"' in check("from layers import SCALES\n")
    guide = (ROOT / "docs/guide/infer.md").read_text(encoding="utf-8")
    assert "python -m numty_infer src/ --stubs stubs/\nMYPYPATH=stubs:src mypy app.py\n" in guide


def test_stub_of_a_module_with_unseen_names() -> None:
    src = "import numpy as np\nfrom shapes import *\n\ndef f(x):\n    n, m = x.shape\n    return x.T\n"
    stub = render_stub(src, infer_source(src, default_dtype="F64").functions)
    assert stub.endswith("def __getattr__(name: str) -> Any: ...\n")
    assert "__getattr__" not in render_stub(src.replace("from shapes import *\n", ""), infer_source(
        src.replace("from shapes import *\n", ""), default_dtype="F64").functions)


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

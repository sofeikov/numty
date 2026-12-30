"""Tests for centralized ceilings and boundary catches in numty_infer and numty_codmod."""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import shaperules as sr
from numty_infer import infer_source
from numty_infer._chains import ObservedArray, _seen_calls
from numty_infer._dialects import aliases_of_module
from numty_infer._guards import guard_for_source
from numty_infer._layers import (
    extract_class_layers,
    mlx_nn_names_of_module,
    module_int_constants,
    nn_aliases_of_module,
)
from numty_infer._limits import (
    MAX_CHAIN_STEPS,
    MAX_FACTS,
    MAX_FUNC_STMTS,
    MAX_HARVEST_CALLS_PER_FUNC,
    MAX_LAYER_PARAM,
    MAX_PARAMS,
    MAX_RANK,
    MAX_SEQUENTIAL_LAYERS,
)
from numty_infer._repair import repairs_for_source


def _chained_body(total_steps: int, var: str = "x", chunk: int = 3) -> str:
    """Build straight-line statements totaling at least ``total_steps`` steps under ``MAX_FUNC_STMTS``."""
    lines: list[str] = []
    emitted = 0
    while emitted < total_steps:
        step = min(chunk, total_steps - emitted)
        expr = var
        for _ in range(step):
            expr = f"np.sin({expr})"
        lines.append(f"    {var} = {expr}")
        emitted += step
    return "\n".join(lines)


def test_limits_match_shaperules() -> None:
    assert MAX_CHAIN_STEPS == sr.chains.MAX_CHAIN_STEPS
    assert MAX_FACTS == sr.facts.MAX_FACTS


def test_chain_steps_ceiling() -> None:
    # ~90 statements totaling >256 chain steps (stays well under MAX_FUNC_STMTS=300).
    body = _chained_body(MAX_CHAIN_STEPS + 10)
    src = f"import numpy as np\n\ndef f(x):\n{body}\n    return x\n\n_ = f(np.zeros((4,)))\n"

    res = infer_source(src, default_dtype="F64")
    assert len(res.functions) == 1
    fn = res.functions[0]
    assert not fn.complete
    assert fn.skipped_reason is not None
    assert str(MAX_CHAIN_STEPS) in fn.skipped_reason

    gsrc = (
        "import numpy as np\n"
        "from numty import F64, n\n\n"
        f"def f(x: F64[n]) -> F64[n]:\n{body}\n    return x\n"
    )
    fg = guard_for_source(gsrc, "f")
    assert fg is not None
    assert not fg.complete
    assert any(str(MAX_CHAIN_STEPS) in r for r in fg.incomplete_reasons)


def test_diamond_inlining_exceeds_inlined_steps() -> None:
    # 70 steps per leaf * 2 in mid * 2 in top = 280 > 256 total inlined steps.
    leaf_body = _chained_body(70)
    src = (
        "import numpy as np\n\n"
        f"def leaf(x):\n{leaf_body}\n    return x\n\n"
        "def mid(x):\n    return leaf(leaf(x))\n\n"
        "def top(x):\n    return mid(mid(x))\n\n"
        "_ = top(np.zeros((4,)))\n"
    )

    res = infer_source(src, default_dtype="F64")
    top = next(fn for fn in res.functions if fn.name == "top")
    assert not top.complete
    assert top.returns is None

    gsrc = (
        "import numpy as np\n"
        "from numty import F64, n\n\n"
        f"def leaf(x: F64[n]) -> F64[n]:\n{leaf_body}\n    return x\n\n"
        "def mid(x: F64[n]) -> F64[n]:\n    return leaf(leaf(x))\n\n"
        "def top(x: F64[n]) -> F64[n]:\n    return mid(mid(x))\n"
    )
    fg = guard_for_source(gsrc, "top")
    assert fg is not None
    assert not fg.complete
    assert any("inlined" in r or "256" in r for r in fg.incomplete_reasons)


def test_func_stmts_ceiling() -> None:
    body = "\n".join("    x = np.sin(x)" for _ in range(MAX_FUNC_STMTS + 5))
    src = f"import numpy as np\n\ndef big(x):\n{body}\n    return x\n"

    res = infer_source(src, default_dtype="F64")
    assert len(res.functions) == 1
    assert not res.functions[0].complete
    assert res.functions[0].skipped_reason is not None
    assert str(MAX_FUNC_STMTS) in res.functions[0].skipped_reason

    gsrc = f"import numpy as np\nfrom numty import F64, n\n\ndef big(x: F64[n]) -> F64[n]:\n{body}\n    return x\n"
    fg = guard_for_source(gsrc, "big")
    assert fg is not None
    assert not fg.complete
    assert any(str(MAX_FUNC_STMTS) in r for r in fg.incomplete_reasons)


def test_facts_ceiling() -> None:
    # Pack >128 facts into fewer than MAX_FUNC_STMTS (300) statements using `and`.
    conds = [f"x.shape[{i}] >= 1" for i in range(16)]
    for i in range(16):
        for j in range(i + 1, 16):
            conds.append(f"x.shape[{i}] != x.shape[{j}]")
    assert len(conds) > MAX_FACTS
    chunk_size = 4
    asserts = "\n".join(
        "    assert " + " and ".join(conds[i : i + chunk_size])
        for i in range(0, len(conds), chunk_size)
    )
    dims = " ".join(f"d{i}" for i in range(16))
    unpack = ", ".join(f"d{i}" for i in range(16))

    src = (
        "import numpy as np\n\n"
        "def f(x):\n"
        f"    {unpack} = x.shape\n"
        f"{asserts}\n"
        "    return np.sin(x)\n"
    )
    res = infer_source(src, default_dtype="F64")
    assert len(res.functions) == 1
    assert not res.functions[0].complete

    gsrc = (
        "import numpy as np\n"
        "from numty import F64\n\n"
        f'def f(x: F64["{dims}"]) -> F64["{dims}"]:\n'
        f"{asserts}\n"
        "    return np.sin(x)\n"
    )
    fg = guard_for_source(gsrc, "f")
    assert fg is not None
    assert not fg.complete
    assert any("facts" in r and str(MAX_FACTS) in r for r in fg.incomplete_reasons)


def test_rank_ceiling_33d_param() -> None:
    dims = " ".join(f"d{i}" for i in range(MAX_RANK + 1))
    src = (
        "import numpy as np\n"
        "from numty import F64\n\n"
        f'def f(x: F64["{dims}"]) -> F64["{dims}"]:\n'
        "    return np.sin(x)\n"
    )

    res = infer_source(src, default_dtype="F64")
    assert len(res.functions) == 1
    assert not res.functions[0].complete
    assert res.functions[0].skipped_reason is not None
    assert str(MAX_RANK) in res.functions[0].skipped_reason

    fg = guard_for_source(src, "f")
    assert fg is not None
    assert not fg.complete
    assert any(str(MAX_RANK) in r for r in fg.incomplete_reasons)


def test_params_ceiling() -> None:
    count = MAX_PARAMS + 1
    params = ", ".join(f"x{i}" for i in range(count))
    src = f"import numpy as np\n\ndef f({params}):\n    return np.sin(x0)\n"

    res = infer_source(src, default_dtype="F64")
    assert len(res.functions) == 1
    assert not res.functions[0].complete
    assert res.functions[0].skipped_reason is not None
    assert str(MAX_PARAMS) in res.functions[0].skipped_reason

    typed_params = ", ".join(f"x{i}: F64[n]" for i in range(count))
    gsrc = f"import numpy as np\nfrom numty import F64, n\n\ndef f({typed_params}) -> F64[n]:\n    return np.sin(x0)\n"
    fg = guard_for_source(gsrc, "f")
    assert fg is not None
    assert not fg.complete
    assert any(str(MAX_PARAMS) in r for r in fg.incomplete_reasons)


def test_sequential_and_conv_param_ceilings() -> None:
    too_many = ", ".join("nn.ReLU()" for _ in range(MAX_SEQUENTIAL_LAYERS + 1))
    just_ok = ", ".join("nn.ReLU()" for _ in range(MAX_SEQUENTIAL_LAYERS))
    huge_k = MAX_LAYER_PARAM + 1
    src = (
        "import torch.nn as nn\n\n"
        "class Net(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        f"        self.ok_seq = nn.Sequential({just_ok})\n"
        f"        self.big_seq = nn.Sequential({too_many})\n"
        f"        self.big_conv = nn.Conv2d(4, 4, kernel_size={huge_k}, padding={huge_k // 2})\n"
        "        self.ok_conv = nn.Conv2d(4, 4, kernel_size=3, padding=1)\n"
    )
    tree = ast.parse(src)
    aliases = aliases_of_module(tree)
    nn_alias, nn_direct = nn_aliases_of_module(tree)
    mlx_nn = mlx_nn_names_of_module(tree)
    consts = module_int_constants(tree)
    cls = next(stmt for stmt in tree.body if isinstance(stmt, ast.ClassDef))
    layers = extract_class_layers(cls, aliases, nn_alias, nn_direct, consts, mlx_nn)
    assert "ok_seq" in layers
    assert "big_seq" not in layers
    assert "ok_conv" in layers
    assert "big_conv" not in layers


def test_seen_calls_capped() -> None:
    callsites = {
        "x": [ObservedArray(rank=1, dtype="F64", shape=(i + 1,)) for i in range(MAX_HARVEST_CALLS_PER_FUNC + 50)]
    }
    seen = _seen_calls(callsites, {"x": ("x__0",)})
    assert len(seen) == MAX_HARVEST_CALLS_PER_FUNC


def test_codmod_guards_and_repairs_handle_limits_gracefully(tmp_path: Path) -> None:
    dims = " ".join(f"d{i}" for i in range(MAX_RANK + 1))
    body = _chained_body(MAX_CHAIN_STEPS + 10)
    src = (
        "import numpy as np\n"
        "from numty import F64, n\n\n"
        f'def high_rank(x: F64["{dims}"]) -> F64["{dims}"]:\n'
        "    return np.sin(x)\n\n"
        "def long_chain(x: F64[n]) -> F64[n]:\n"
        f"{body}\n"
        "    return x\n"
    )
    target = tmp_path / "sample.py"
    target.write_text(src, encoding="utf-8")

    proc_guards = subprocess.run(
        [sys.executable, "-m", "numty_codmod", "--guards", str(target)],
        capture_output=True,
        text=True,
    )
    assert proc_guards.returncode == 0, proc_guards.stderr
    assert "incomplete" in proc_guards.stderr
    assert "high_rank" in proc_guards.stderr
    assert "long_chain" in proc_guards.stderr

    proc_repairs = subprocess.run(
        [sys.executable, "-m", "numty_codmod", "--repairs", str(target)],
        capture_output=True,
        text=True,
    )
    assert proc_repairs.returncode == 0, proc_repairs.stderr
    assert repairs_for_source(src) == []

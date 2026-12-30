"""Tests for numty_infer: single-file annotation inference via shaperules.requires.

Unit tests pin exact inferred diffs, source preservation, dtype/rank cues,
and guard notes; end-to-end tests run mypy with numty_plugin on the emitted
code to verify that valid code checks clean and seeded bugs are caught.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from numty_infer import infer_source, main, verify_source
from tests._mypy_cache import INFER_CONFIG, get_seed_cache, worker_cache

ROOT = Path(__file__).resolve().parent.parent


def _verify(src: str, name: str = "sample.py") -> tuple[bool, str]:
    seed = get_seed_cache("infer-plain", config_text=INFER_CONFIG)
    cache = worker_cache("infer", seed)
    return verify_source(src, filename=name, cache_dir=str(cache))


# ---------------------------------------------------------------------------
# Core inference: matmul, broadcast, reductions, symbolic offsets, joins
# ---------------------------------------------------------------------------

def test_linear_max_from_callsite() -> None:
    src = (
        "import numpy as np\n"
        "\n"
        "\n"
        "def linear_max(x, w, bias):\n"
        "    return np.max(x @ w + bias, axis=-1)\n"
        "\n"
        "\n"
        "out = linear_max(np.zeros((32, 784)), np.zeros((784, 10)), np.zeros(10))\n"
    )
    res = infer_source(src, filename="mlp.py")
    assert res.warnings == []
    assert res.source_out == (
        "import numpy as np\n"
        "from typing import TypeVar\n"
        "from numty import F64\n"
        'k = TypeVar("k", bound=int)\n'
        'n = TypeVar("n", bound=int)\n'
        "\n"
        "\n"
        'def linear_max(x: F64["n m"], w: F64["m k"], bias: F64[k]) -> F64[n]:\n'
        "    return np.max(x @ w + bias, axis=-1)\n"
        "\n"
        "\n"
        "out = linear_max(np.zeros((32, 784)), np.zeros((784, 10)), np.zeros(10))\n"
    )
    assert len(res.functions) == 1
    assert res.functions[0].guard_notes == ("k >= 2",)
    assert res.functions[0].complete is True
    assert "--- a/mlp.py" in res.diff
    assert "+++ b/mlp.py" in res.diff


def test_shape_unpack_uses_prelude_names_without_typevars() -> None:
    src = (
        "import numpy as np\n"
        "\n"
        "\n"
        "def forward(x, w, b):\n"
        "    batch, inp = x.shape\n"
        "    _, hid = w.shape\n"
        "    (c,) = b.shape\n"
        "    return x @ w + b\n"
    )
    res = infer_source(src, default_dtype="F64")
    assert res.warnings == []
    # `hid` is a numty prelude dim, so no `TypeVar` declaration is needed.
    assert "TypeVar" not in res.source_out
    assert "from numty import F64, hid\n" in res.source_out
    assert 'def forward(x: F64["batch inp"], w: F64["inp hid"], b: F64[hid]) -> F64["batch hid"]:' in res.source_out


def test_symbolic_diff_and_offsets() -> None:
    src = (
        "import numpy as np\n"
        "\n"
        "\n"
        "def diff_features(signal, offsets):\n"
        "    b, t = signal.shape\n"
        "    (o,) = offsets.shape\n"
        "    return signal[:, 1:] - signal[:, :-1] + np.diff(offsets)[:, None]\n"
    )
    res = infer_source(src, default_dtype="F64")
    assert res.warnings == []
    assert (
        'def diff_features(signal: F64["b t"], offsets: F64["b+1"]) -> F64["b t-1"]:'
        in res.source_out
    )
    # Guard notes must never leak internal axis names (`offsets__0`).
    for note in res.functions[0].guard_notes:
        assert "__" not in note


def test_reshape_symbolic_divisor_degrades_nonlinear_and_reports_guard() -> None:
    src = (
        "import numpy as np\n"
        "\n"
        "\n"
        "def split_heads(x):\n"
        "    b, s, d = x.shape\n"
        "    return x.reshape(b, s, 4, -1)\n"
    )
    res = infer_source(src, default_dtype="F32")
    assert res.warnings == []
    assert 'def split_heads(x: F32["b s d"]) -> F32["b s 4 int"]:' in res.source_out
    assert any("% 4 == 0" in note for note in res.functions[0].guard_notes)


def test_concatenate_propagates_rank_and_sums_axis() -> None:
    src = (
        "import numpy as np\n"
        "\n"
        "\n"
        "def concat_cols(a, b):\n"
        "    rows, c1 = a.shape\n"
        "    return np.concatenate([a, b], axis=1)\n"
    )
    res = infer_source(src, default_dtype="F64")
    assert res.warnings == []
    assert 'def concat_cols(a: F64["rows c1"], b: F64["rows n"]) -> F64["rows c1+n"]:' in res.source_out


def test_transpose_and_assert_ndim_cues() -> None:
    src = (
        "import numpy as np\n"
        "\n"
        "\n"
        "def permute_last(x):\n"
        "    assert x.ndim == 3\n"
        "    return x.transpose((0, 2, 1))\n"
    )
    res = infer_source(src, default_dtype="F64")
    assert 'def permute_last(x: F64["n m k"]) -> F64["n k m"]:' in res.source_out


def test_full_reduction_returns_scalar_not_array() -> None:
    src = (
        "import numpy as np\n"
        "\n"
        "\n"
        "def energy(x):\n"
        "    n, m = x.shape\n"
        "    return np.sum(x * x)\n"
    )
    res = infer_source(src, default_dtype="F64")
    assert 'def energy(x: F64["n m"]):' in res.source_out
    assert res.functions[0].returns is None


def test_method_inside_class_skips_self() -> None:
    src = (
        "import numpy as np\n"
        "\n"
        "\n"
        "class Layer:\n"
        "    def apply(self, x, w):\n"
        "        b, d = x.shape\n"
        "        k, h = w.shape\n"
        "        return x @ w\n"
    )
    res = infer_source(src, default_dtype="F32")
    assert 'def apply(self, x: F32["b d"], w: F32["d h"]) -> F32["b h"]:' in res.source_out
    assert res.functions[0].qualname == "Layer.apply"


# ---------------------------------------------------------------------------
# Dtypes: call-site inference, widening, required default dtype
# ---------------------------------------------------------------------------

def test_unknown_dtype_without_default_skips_cleanly() -> None:
    src = (
        "import numpy as np\n"
        "\n"
        "\n"
        "def proj(x, w):\n"
        "    b, d = x.shape\n"
        "    k, h = w.shape\n"
        "    return x @ w\n"
    )
    res = infer_source(src)
    assert res.source_out == src
    assert res.diff == ""
    assert len(res.functions) == 1
    assert res.functions[0].skipped_reason is not None
    assert "--default-dtype" in res.functions[0].skipped_reason


def test_mixed_float_callsites_widen_to_floating() -> None:
    src = (
        "import numpy as np\n"
        "\n"
        "\n"
        "def scale(x):\n"
        "    return x * 2.0\n"
        "\n"
        "\n"
        "scale(np.zeros((4, 8), dtype=np.float32))\n"
        "scale(np.zeros((4, 8), dtype=np.float64))\n"
    )
    res = infer_source(src)
    assert "from numty import Floating\n" in res.source_out
    assert 'def scale(x: Floating["n m"]) -> Floating["n m"]:' in res.source_out


def test_invalid_default_dtype_raises() -> None:
    with pytest.raises(ValueError, match="unknown default_dtype"):
        infer_source("import numpy as np\n", default_dtype="F128")


# ---------------------------------------------------------------------------
# Source preservation, shadowing safety, partial annotations
# ---------------------------------------------------------------------------

def test_preserves_comments_future_import_multiline_and_crlf() -> None:
    src = (
        '"""Module doc."""\r\n'
        "from __future__ import annotations\r\n"
        "import numpy as np\r\n"
        "\r\n"
        "\r\n"
        "def f(\r\n"
        "    x,  # input matrix\r\n"
        "    w,  # weight matrix\r\n"
        "    opts={1: 2},  # colon inside default\r\n"
        "):\r\n"
        "    batch, inp = x.shape\r\n"
        "    _, out = w.shape\r\n"
        "    return x @ w\r\n"
    )
    res = infer_source(src, default_dtype="F64")
    assert "\r\n" in res.source_out
    # Must stay pure CRLF (no mixed LF).
    assert res.source_out.replace("\r\n", "") == res.source_out.replace("\r\n", "").replace("\n", "")
    expected_header = (
        '"""Module doc."""\r\n'
        "from __future__ import annotations\r\n"
        "import numpy as np\r\n"
        "from numty import F64\r\n"
    )
    assert expected_header in res.source_out
    assert '    x: F64["batch inp"],  # input matrix\r\n' in res.source_out
    assert '    w: F64["inp out"],  # weight matrix\r\n' in res.source_out
    assert '    opts={1: 2},  # colon inside default\r\n) -> F64["batch out"]:\r\n' in res.source_out


def test_does_not_overwrite_existing_annotations_or_duplicate_imports() -> None:
    src = (
        "import numpy as np\n"
        "from numty import F64\n"
        "\n"
        "\n"
        'def f(x: F64["batch inp"], w):\n'
        "    _, out = w.shape\n"
        "    return x @ w\n"
    )
    res = infer_source(src, default_dtype="F64")
    assert res.source_out.count("from numty import") == 1
    assert 'def f(x: F64["batch inp"], w: F64["inp out"]) -> F64["batch out"]:' in res.source_out
    ok, out = _verify(res.source_out, "partial.py")
    assert ok, out


def test_fallback_names_avoid_module_globals() -> None:
    src = (
        "import numpy as np\n"
        "n = 10\n"
        "\n"
        "\n"
        "def add_bias(x, b):\n"
        "    return x + b\n"
        "\n"
        "\n"
        "add_bias(np.zeros((4, 8)), np.zeros(8))\n"
    )
    res = infer_source(src)
    assert res.warnings == []
    # `n` is bound at module level, so fallback dims must skip `n` and emit a safe TypeVar.
    assert 'n = TypeVar("n"' not in res.source_out
    assert "def add_bias(" in res.source_out


# ---------------------------------------------------------------------------
# End-to-end mypy + numty_plugin verification & bug detection
# ---------------------------------------------------------------------------

def test_e2e_valid_mlp_checks_clean_and_runs() -> None:
    src = (
        "import numpy as np\n"
        "\n"
        "\n"
        "def mlp(x, w1, b1, w2, b2):\n"
        "    h = np.maximum(0.0, x @ w1 + b1)\n"
        "    return h @ w2 + b2\n"
        "\n"
        "\n"
        "y = mlp(\n"
        "    np.zeros((16, 4)),\n"
        "    np.zeros((4, 8)),\n"
        "    np.zeros(8),\n"
        "    np.zeros((8, 2)),\n"
        "    np.zeros(2),\n"
        ")\n"
        "assert y.shape == (16, 2)\n"
    )
    res = infer_source(src, filename="mlp.py")
    assert res.diff
    ok, out = _verify(res.source_out, "mlp.py")
    assert ok, out
    # Annotated code must also execute cleanly at runtime.
    ns: dict[str, object] = {}
    exec(compile(res.source_out, "mlp.py", "exec"), ns)


def test_e2e_inferred_signature_catches_seeded_callsite_bug() -> None:
    src = (
        "import numpy as np\n"
        "\n"
        "\n"
        "def predict(x, w, b):\n"
        "    batch, features = x.shape\n"
        "    _, classes = w.shape\n"
        "    (c,) = b.shape\n"
        "    return x @ w + b\n"
        "\n"
        "\n"
        "ok = predict(np.zeros((32, 784)), np.zeros((784, 10)), np.zeros(10))\n"
        "bad = predict(np.zeros((32, 784)), np.zeros((10, 784)), np.zeros(10))\n"
    )
    res = infer_source(src, filename="predict.py")
    assert (
        'def predict(x: F64["batch features"], w: F64["features classes"], b: F64[classes]) -> F64["batch classes"]:'
        in res.source_out
    )
    ok, out = _verify(res.source_out, "predict.py")
    assert not ok
    assert "numty-callsite" in out
    assert "features" in out


def test_e2e_symbolic_diff_checks_clean_and_runs() -> None:
    src = (
        "import numpy as np\n"
        "\n"
        "\n"
        "def diff_features(signal, offsets):\n"
        "    b, t = signal.shape\n"
        "    (o,) = offsets.shape\n"
        "    return signal[:, 1:] - signal[:, :-1] + np.diff(offsets)[:, None]\n"
        "\n"
        "\n"
        "out = diff_features(np.zeros((5, 10)), np.zeros(6))\n"
        "assert out.shape == (5, 9)\n"
    )
    res = infer_source(src, default_dtype="F64", filename="diff_feat.py")
    ok, out = _verify(res.source_out, "diff_feat.py")
    assert ok, out
    ns: dict[str, object] = {}
    exec(compile(res.source_out, "diff_feat.py", "exec"), ns)


# ---------------------------------------------------------------------------
# CLI behavior: --diff (default), --in-place, --verify, --json, --show-guards
# ---------------------------------------------------------------------------

def test_cli_diff_in_place_json_and_verify(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    target = tmp_path / "layer.py"
    original = (
        "import numpy as np\n"
        "\n"
        "\n"
        "def linear(x, w, bias):\n"
        "    return np.max(x @ w + bias, axis=-1)\n"
        "\n"
        "\n"
        "linear(np.zeros((8, 4)), np.zeros((4, 3)), np.zeros(3))\n"
    )
    target.write_text(original, encoding="utf-8")

    # Default: unified diff on stdout, file untouched.
    rc = main(["numty_infer", str(target)])
    assert rc == 0
    captured = capsys.readouterr()
    assert 'def linear(x: F64["n m"], w: F64["m k"], bias: F64[k]) -> F64[n]:' in captured.out
    assert target.read_text(encoding="utf-8") == original

    # --json + --show-guards
    rc = main(["numty_infer", "--json", "--show-guards", str(target)])
    assert rc == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["changed"] is True
    assert payload["functions"][0]["guard_notes"] == ["k >= 2"]
    assert "requires k >= 2" in captured.err

    # --in-place --verify
    rc = main(["numty_infer", "--in-place", "--verify", str(target)])
    assert rc == 0
    assert 'def linear(x: F64["n m"], w: F64["m k"], bias: F64[k]) -> F64[n]:' in target.read_text(encoding="utf-8")


def test_cli_verify_failure_leaves_file_untouched(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    target = tmp_path / "buggy.py"
    original = (
        "import numpy as np\n"
        "\n"
        "\n"
        "def predict(x, w, b):\n"
        "    batch, features = x.shape\n"
        "    _, classes = w.shape\n"
        "    (c,) = b.shape\n"
        "    return x @ w + b\n"
        "\n"
        "\n"
        "predict(np.zeros((32, 784)), np.zeros((10, 784)), np.zeros(10))\n"
    )
    target.write_text(original, encoding="utf-8")

    rc = main(["numty_infer", "--in-place", "--verify", str(target)])
    assert rc == 1
    captured = capsys.readouterr()
    assert "verification failed" in captured.err
    assert "numty-callsite" in captured.err
    assert target.read_text(encoding="utf-8") == original


def test_cli_module_invocation(tmp_path: Path) -> None:
    target = tmp_path / "m.py"
    target.write_text(
        "import numpy as np\n\ndef f(x, w):\n    b, d = x.shape\n    _, h = w.shape\n    return x @ w\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, "-m", "numty_infer", "--default-dtype", "F64", str(target)],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    assert 'def f(x: F64["b d"], w: F64["d h"]) -> F64["b h"]:' in proc.stdout


def test_docs_and_readme_example_pinned(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Pin the exact diff and guard output shown in README.md and docs/guide/infer.md."""
    src = (
        "import numpy as np\n"
        "\n"
        "\n"
        "def forward(x, w, b):\n"
        "    batch, inp = x.shape\n"
        "    _, hid = w.shape\n"
        "    (c,) = b.shape\n"
        "    return x @ w + b\n"
        "\n"
        "\n"
        "def diff_features(signal, offsets):\n"
        "    b, t = signal.shape\n"
        "    (o,) = offsets.shape\n"
        "    return signal[:, 1:] - signal[:, :-1] + np.diff(offsets)[:, None]\n"
    )
    res = infer_source(src, default_dtype="F64", filename="model.py")
    expected_diff = (
        "--- a/model.py\n"
        "+++ b/model.py\n"
        "@@ -1,14 +1,15 @@\n"
        " import numpy as np\n"
        "+from numty import F64, hid\n"
        " \n"
        " \n"
        "-def forward(x, w, b):\n"
        '+def forward(x: F64["batch inp"], w: F64["inp hid"], b: F64[hid]) -> F64["batch hid"]:\n'
        "     batch, inp = x.shape\n"
        "     _, hid = w.shape\n"
        "     (c,) = b.shape\n"
        "     return x @ w + b\n"
        " \n"
        " \n"
        "-def diff_features(signal, offsets):\n"
        '+def diff_features(signal: F64["b t"], offsets: F64["b+1"]) -> F64["b t-1"]:\n'
        "     b, t = signal.shape\n"
        "     (o,) = offsets.shape\n"
        "     return signal[:, 1:] - signal[:, :-1] + np.diff(offsets)[:, None]\n"
    )
    assert res.diff == expected_diff
    ok, out = _verify(res.source_out, "model.py")
    assert ok, out

    heads = tmp_path / "heads.py"
    heads.write_text(
        "import numpy as np\n"
        "\n"
        "\n"
        "def split_heads(x):\n"
        "    b, s, d = x.shape\n"
        "    return x.reshape(b, s, 4, -1)\n",
        encoding="utf-8",
    )
    rc = main(["numty_infer", "--default-dtype", "F32", "--show-guards", str(heads)])
    assert rc == 0
    captured = capsys.readouterr()
    assert ":4: note: split_heads requires d % 4 == 0; b*s >= 1" in captured.err

"""`numty_codmod --repairs`: the one edit after which a function returns its declared shape (issue 597).

Each repaired module is checked three ways: the text of the edits, mypy
with the plugin (an error in every function before, none after), and
numpy, which gives the declared shapes and the values meant.
"""
import ast
import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from numty_codmod import codemod_source
from numty_infer._repair import repairs_for_source
from tests.test_static import ROOT, _errors_by_line, run_mypy

FLAGS = ("--show-column-numbers", "--show-error-end")

BROKEN = '''\
import numpy as np

from numty import F64


def normalize(x: F64["B N"]) -> F64["B N"]:
    total = x.sum(axis=-1)  # row sums
    return x / total


def softmax(x: F64["B T D"]) -> F64["B T D"]:
    """Over the last axis."""
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / np.sum(e, axis=2)


def zscore(x: F64["B N"]) -> F64["B N"]:
    m = x.mean(axis=-1)
    s = x.std(axis=1)
    return (x - m) / s


def scores(q: F64["N D"], k: F64["K D"]) -> F64["N K"]:
    return q @ k / np.sqrt(k.shape[1])


def covariance(x: F64["N D"]) -> F64["D D"]:
    c = x - x.mean(axis=0)
    return c @ c / x.shape[0]


def heads(x: F64["B T H*D"], w: F64["H D"]) -> F64["B H T D"]:
    y = x.reshape(x.shape[0], x.shape[1], w.shape[0], -1)
    return y.swapaxes(1, 3)


def join(x: F64["N D"], y: F64["N K"]) -> F64["N D+K"]:
    return np.concatenate([x, y])


def totals(x: F64["B N D"]) -> F64["B N"]:
    return (
        x.sum(
            axis=1,  # which one?
        )
    )
'''

FIXED = [
    ("    total = x.sum(axis=-1)", "    total = x.sum(axis=-1, keepdims=True)"),
    ("np.sum(e, axis=2)", "np.sum(e, axis=2, keepdims=True)"),
    ("x.mean(axis=-1)", "x.mean(axis=-1, keepdims=True)"),
    ("x.std(axis=1)", "x.std(axis=1, keepdims=True)"),
    ("q @ k /", "q @ k.swapaxes(0, 1) /"),
    ("c @ c /", "c.swapaxes(0, 1) @ c /"),
    ("y.swapaxes(1, 3)", "y.swapaxes(1, 2)"),
    ("np.concatenate([x, y])", "np.concatenate([x, y], axis=1)"),
    ("            axis=1,  # which", "            axis=2,  # which"),
]

VALUES = '''

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x = rng.random((5, 4))
    b = rng.random((2, 5, 12))
    assert np.allclose(normalize(x).sum(axis=1), 1)
    assert np.allclose(softmax(b).sum(axis=2), 1)
    assert np.allclose(zscore(x).mean(axis=1), 0) and np.allclose(zscore(x).std(axis=1), 1)
    assert np.allclose(scores(x, x[:3]), np.einsum("nd,kd->nk", x, x[:3]) / 2)
    assert np.allclose(covariance(x), np.cov(x, rowvar=False, bias=True))
    split = heads(b, np.zeros((3, 4)))
    assert split.shape == (2, 3, 5, 4) and split[1, 2, 3, 1] == b[1, 3, 2 * 4 + 1]
    assert join(x, x[:, :1]).shape == (5, 5)
    assert np.allclose(totals(b), np.einsum("bnd->bn", b))
    print("ok")
'''


def _repaired(src: str) -> tuple[str, list[str]]:
    return codemod_source(src, repairs=True)


def test_only_the_one_edit_of_each_function_changes() -> None:
    out, notes = _repaired(BROKEN)
    expected = BROKEN
    for before, after in FIXED:
        assert expected.count(before) == 1, before
        expected = expected.replace(before, after)
    assert out == expected
    assert notes[0] == "line 6: repaired normalize: line 7, x.sum(axis=-1): keepdims False -> True"
    assert notes[3] == "line 23: repaired scores: line 24: k.swapaxes(0, 1) in place of k"
    assert len(notes) == 8 and all("repaired" in note for note in notes)
    assert _repaired(out) == (out, [])
    assert codemod_source(BROKEN) == (BROKEN, [])


def test_mypy_and_numpy_agree(tmp_path: Path) -> None:
    before, after = tmp_path / "repairs_before.py", tmp_path / "repairs_after.py"
    before.write_text(BROKEN)
    after.write_text(_repaired(BROKEN)[0] + VALUES)
    broken = _errors_by_line(run_mypy(before, flags=FLAGS))
    assert sorted(broken) == [8, 14, 20, 24, 29, 34, 38, 43], broken
    result = run_mypy(after, flags=FLAGS)
    assert result.returncode == 0, result.stdout
    run = subprocess.run(
        [sys.executable, str(after)], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(ROOT)}
    )
    assert run.stdout == "ok\n", run.stderr


def _function(signature: str, *body: str) -> str:
    lines = "\n".join(f"    {line}" for line in body)
    return f"import numpy as np\nfrom numty import F64\n\n\ndef f({signature}:\n{lines}\n"


@pytest.mark.parametrize(
    ("signature", "body"),
    [
        # Right already.
        ('x: F64["B N"]) -> F64["B N"]', ["return x / x.sum(axis=-1, keepdims=True)"]),
        ('x: F64["N N"]) -> F64["N N"]', ["return x / x.sum(axis=-1)"]),
        ('x: F64["B N"]) -> F64["B N"]', ["return x / np.max(x)"]),
        # Something in it is not known.
        ('x: F64["B N"], k) -> F64["B N"]', ["return x * k / x.sum(axis=1)"]),
        ('x: F64["B N"], m: F64["B N"]) -> F64["B N"]', ["return x / np.sum(x, axis=1, where=m)"]),
        ('x: F64["B N"]) -> F64["B N"]', ["s = helper(x)", "return x / x.sum(axis=1) * s"]),
        ('x: F64["B N"]) -> F64["B N"]', ["return x / x.sum(1, None, None, True)"]),
        ('x: F64["B N"]) -> F64["B N"]', ["return x / np.percentile(x, 1)"]),
        ('x: F64["N M"], n: int) -> F64["M N"]', ["return x.reshape(n, -1)"]),
        # Not straight-line code, or a parameter that is no longer what was passed.
        ('x: F64["B N"]) -> F64["B N"]', ["for _ in range(3):", "    x = x * 2", "return x / x.sum(axis=1)"]),
        ('x: F64["B N"], c: bool) -> F64["B N"]', ["if c:", "    return x", "return x / x.sum(axis=1)"]),
        ('x: F64["B N"]) -> F64["B N"]', ["x = x.T", "return x / x.sum(axis=1)"]),
        ('x: F64["B N"]) -> F64["B N"]', ["y = x * 2", "y /= y.sum(axis=1)", "return y"]),
        # An edit would change what another line reads.
        ('x: F64["B N"]) -> F64["B N"]', ["m = x.sum(axis=1)", "assert m.ndim == 1", "return x / m"]),
        ('x: F64["B N"]) -> F64["B N"]', ["m = x.sum(axis=1)", "if len(m) < 2:", "    raise E", "return x / m"]),
        ('x: F64["B N"]) -> F64["B N"]', ["m = x.sum(axis=1)", "return x / m / m.shape[-1]"]),
        ('x: F64["B N"]) -> F64["B N"]', ["m = x.sum(axis=1)", "B, = m.shape", "return x / m / B"]),
        ('x: F64["B N"]) -> F64["B N"]', ["m = x.sum(axis=1)", "square = m @ m", "return x / m"]),
        ('x: F64["B N"]) -> F64["B N"]', ["m = x.sum(axis=1)", "helper(m)", "return x / m"]),
        # The axis is a variable.
        ('x: F64["B N"], axis: int) -> F64["B N"]', ["return x / x.sum(axis=axis)"]),
        ('x: F64["B N"], keep: bool) -> F64["B N"]', ["return x / x.sum(axis=1, keepdims=keep)"]),
        ('x: F64["B N M"], i: int) -> F64["B M N"]', ["return x.swapaxes(i, 1)"]),
        # No size to speak of.
        ('x: F64["*B N"]) -> F64["*B N"]', ["return x / x.sum(axis=-1)"]),
        ("x: F64[int, 3]) -> F64[3, int]", ["return x * 2"]),
        # No edit, or only a reshape that mixes the axes.
        ('x: F64["N D"], b: F64["K"]) -> F64["N D"]', ["return x + b"]),
        ('x: F64["N 4"]) -> F64["2 N"]', ["return x * 2"]),
        ('x: F64["2 6"]) -> F64["3 4"]', ["return x.reshape(2, 6)"]),
        # The shape does not say which `N` goes where.
        ('x: F64["N N M"]) -> F64["N M N"]', ["return np.exp(x)"]),
        # A reshape that fits and mixes what an earlier line merged.
        ('x: F64["B H T D"]) -> F64["B T H*D"]', ["b, h, t, d = x.shape", "return x.reshape(b, h * t, d)"]),
        ('x: F64["B C H W"]) -> F64["B H W C"]', ["y = x.reshape(x.shape[0], -1)", "return np.exp(y)"]),
        ('x: F64["B C H W"]) -> F64["B H W C"]', ["y = x.reshape(x.shape[0], -1)", "return y + y * 2"]),
        ('x: F64["N M"]) -> F64["M N"]', ["return x.ravel()"]),
        ('x: F64["3 4"]) -> F64["4 3"]', ["return x.ravel()"]),
        ('x: F64["N*M"]) -> F64["M N"]', ["return x * 2"]),
        ('x: F64["N M"], y: F64["K M"]) -> F64["M N+K"]', ["return np.concatenate([x, y]).ravel()"]),
        # Declared `D` rows of `H`.
        ('x: F64["B H T D"]) -> F64["B T D*H"]', ["return x * 2"]),
        # The other operand has `H` rows of `T`, and a reshape of `m` gives `T` rows of `H`.
        ('x: F64["H*T"], m: F64["T H"]) -> F64["H*T"]', ["return x * m"]),
        ('x: F64["H*T"], m: F64["T H"]) -> F64["H*T"]', ["z = np.exp(m)", "return x * z"]),
        ('x: F64["B T H D"], y: F64["B T D*H"]) -> F64["B T D*H"]', ["return x + y"]),
        ('x: F64["H*T"], m: F64["T H"]) -> F64["2 H*T"]', ["return np.stack([x, m])"]),
        ('x: F64["K H*T"], m: F64["T H"]) -> F64["K"]', ["return x @ m"]),
        ('x: F64["T H"], w: F64["H*T K"]) -> F64["K"]', ["return x @ w"]),
        # Right for the arrays that pass a guard not read here.
        ('a: F64["N K"], b: F64["K N"]) -> F64["N K"]', ["assert a.shape == b.shape", "return a + b"]),
        ('a: F64["N K"], b: F64["K N"]) -> F64["N K"]', ["if a.shape != b.shape:", "    raise E", "return a + b"]),
        (
            'a: F64["N K"], b: F64["N K"]) -> F64["N N"]',
            ["n, k = a.shape", "if not n == k > 0:", "    raise E", "return a @ b"],
        ),
        (
            'a: F64["N K"]) -> F64["N K"]',
            ["if a.ndim != 2 or a.shape[0] != a.shape[1]:", "    raise E", "return a + a.T"],
        ),
        ('a: F64["N K"]) -> F64["N K"]', ["assert is_square(a)", "return a + a.T"]),
        ('a: F64["N K"]) -> F64["N K"]', ["assert (a == a.T).all()", "return a + a.T"]),
        ('a: F64["N K"]) -> F64["N K"]', ["assert a.shape[0] in (1, a.shape[1])", "return a / a.sum(axis=1)"]),
        # Too many factors to search.
        ('a: F64["N*N*M*M*D*D N*N*M*M*D*D"]) -> F64["N*M*D N*M*D N*M*D N*M*D"]', ["return a * 2"]),
    ],
)
def test_left_alone(signature: str, body: list[str]) -> None:
    src = _function(signature, *body)
    assert _repaired(src) == (src, [])


@pytest.mark.parametrize(
    ("signature", "body", "note"),
    [
        (
            'x: F64["T H B"]) -> F64["H"]',
            ["peak = x.max(axis=2)", "return peak.argmax(axis=1)"],
            "line 5: repair skipped for f: 2 edits would do: line 6, x.max(axis=2): axis 2 -> 0; "
            "or line 7, peak.argmax(axis=1): axis 1 -> 0",
        ),
        (
            'x: F64["B T H*D"]) -> F64["B H T D"]',
            ["return x"],
            "line 5: repair skipped for f: make this edit by hand: "
            "line 6: x.reshape((B, T, H, D)).swapaxes(1, 2) in place of x",
        ),
        (
            'x: F64["B N"]) -> F64["B N"]',
            ["return x / x.sum(axis=(1))"],
            "line 5: repair skipped for f: make this edit by hand: line 6, x.sum(axis=1): keepdims False -> True",
        ),
    ],
)
def test_printed_and_not_made(signature: str, body: list[str], note: str) -> None:
    src = _function(signature, *body)
    assert _repaired(src) == (src, [note])


@pytest.mark.parametrize(
    ("signature", "body", "change"),
    [
        ('x: F64["N 1 D"]) -> F64["N D"]', ["return np.squeeze(x, axis=0)"], ("axis=0", "axis=1")),
        # An axis of size 1 in front of the sum, or after it, says no more than `keepdims=True`.
        ('x: F64["B N"]) -> F64["B N"]', ["return x / x.sum(axis=1)"], ("axis=1", "axis=1, keepdims=True")),
        ('x: F64["B N D"]) -> F64["B N"]', ["return x.sum(axis=1)"], ("axis=1", "axis=2")),
        ('x: F64["N K"], s: F64["N"]) -> F64["N K"]', ["return x * s"], ("* s", "* s[..., None]")),
        ('x: F64["N K"], s: F64["N"]) -> F64["N K"]', ["return np.where(x > 0, x, s)"], (", s)", ", s[..., None])")),
        (
            'q: F64["B T D"], k: F64["B S D"], v: F64["B S E"]) -> F64["B T E"]',
            ["return q @ k @ v"],
            ("@ k @", "@ k.swapaxes(1, 2) @"),
        ),
        # `axis=None` and two axes at once fit as well, because the smaller result broadcasts.
        ('x: F64["N D"], s: F64["D"]) -> F64["D"]', ["return x.mean(axis=1) - s"], ("axis=1", "axis=0")),
        ('x: F64["B T D"], w: F64["B D"]) -> F64["B D"]', ["return x.mean(axis=2) + w"], ("axis=2", "axis=1")),
        (
            'x: F64["N D"], w: F64["N K"]) -> F64["N D"]',
            ["return x / w.sum(axis=0, keepdims=True)"],
            ("axis=0", "axis=1"),
        ),
        ('x: F64["B T D"]) -> F64["B T"]', ["return x.max(axis=2) - x.mean(axis=1)"], ("axis=1", "axis=2")),
        (
            'x: F64["B T D"], m: F64["B T"]) -> F64["B D"]',
            ["s = (x * m[..., None]).sum(axis=2)", "n = m.sum(axis=1, keepdims=True)", "return s / n"],
            ("axis=2", "axis=1"),
        ),
        (
            'x: F64["B C H W"]) -> F64["B C"]',
            ["m = x.mean(axis=(2, 3))", "return m - x.max(axis=(1, 2))"],
            ("(1, 2)", "(2, 3)"),
        ),
        # The operands have one order.
        ('x: F64["T*H"], m: F64["T H"]) -> F64["T*H"]', ["return x * m"], ("* m", "* m.reshape((x.shape[0],))")),
        ('x: F64["K T*H"], m: F64["T H"]) -> F64["K"]', ["return x @ m"], ("@ m", "@ m.reshape((x.shape[1],))")),
        # A call at the `return` keeps the sums. Another axis sums other numbers.
        ('a: F64["N N"]) -> F64["N 1"]', ["return a.sum(axis=0, keepdims=True)"], ("True)", "True).swapaxes(0, 1)")),
        ('a: F64["N M"]) -> F64["N 1"]', ["return a.sum(axis=0, keepdims=True)"], ("axis=0", "axis=1")),
        # Nothing else fits here.
        ('x: F64["B T D"]) -> F64["D"]', ["return x.mean(axis=1)"], ("axis=1", "axis=(0, 1)")),
        # A `swapaxes` on x would fit as well, and average over D.
        (
            'x: F64["B D H"], w: F64["K H"]) -> F64["D K"]',
            ["y = x @ w.T", "return (y - y.mean(axis=0)).argmax(axis=1)"],
            ("argmax(axis=1)", "argmax(axis=0)"),
        ),
        # `w[:, None]` fits as well: an axis of size 1 for the `swapaxes` to move.
        (
            'x: F64["T B H"], w: F64["H K"]) -> F64["T B K"]',
            ["return x @ w.swapaxes(0, 1)"],
            ("w.swapaxes(0, 1)", "w.swapaxes(0, 1).swapaxes(0, 1)"),
        ),
        # Every step runs: the change is made to what is returned.
        ('x: F64["N K 1"]) -> F64["N K"]', ["return np.exp(x)"], ("np.exp(x)", "np.exp(x).squeeze(2)")),
        # shaperules 0.20.1 raised ZeroDivisionError.
        (
            'x: F64["T H B D"]) -> F64["B D H"]',
            ["y = x.argmax(axis=(0))", "return y.transpose((1, 0, 2))"],
            ("(1, 0, 2)", "(1, 2, 0)"),
        ),
    ],
)
def test_the_first_of_several_edits(signature: str, body: list[str], change: tuple[str, str]) -> None:
    src = _function(signature, *body)
    out, notes = _repaired(src)
    assert (out, len(notes)) == (src.replace(*change), 1), notes


@pytest.mark.parametrize(
    ("signature", "body", "after"),
    [
        (
            'x: F64["B T D"], w: F64["K D"]) -> F64["B 1 K"]',
            ["return x.sum(axis=1) @ w"],
            ["return x.sum(axis=1, keepdims=True) @ w.swapaxes(0, 1)"],
        ),
        (
            'x: F64["B D"], w: F64["K D"]) -> F64["B K"]',
            ["y = x / x.std(axis=1)", "return y @ w"],
            ["y = x / x.std(axis=1, keepdims=True)", "return y @ w.swapaxes(0, 1)"],
        ),
    ],
)
def test_two_edits_with_an_added_call(signature: str, body: list[str], after: list[str]) -> None:
    out, notes = _repaired(_function(signature, *body))
    assert (out, len(notes)) == (_function(signature, *after), 1), notes


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("np.matmul(w, x)", "np.matmul(x, w)"),
        ("np.dot(w, x + 1)", "np.dot(x + 1, w)"),
        ("w.dot(x)", "x.dot(w)"),
        ("w.dot(x + 1)", "(x + 1).dot(w)"),
        ("w @ (x + 1)", "(x + 1) @ (w)"),
    ],
)
def test_the_operands_of_a_product_exchanged(before: str, after: str) -> None:
    signature = 'x: F64["N D"], w: F64["D K"]) -> F64["N K"]'
    out, notes = _repaired(_function(signature, f"return {before}"))
    assert out == _function(signature, f"return {after}"), notes
    assert "Ref(" not in notes[0]


def test_two_edits_of_one_call() -> None:
    from _numty_source import Source, splice
    from numty_infer._repair import _lowered_functions, _source_edits, _words

    src = _function('x: F64["H T D"]) -> F64["T H"]', "return x.sum(axis=2, keepdims=True)")
    ((_, lowered),) = _lowered_functions(src)
    found = lowered.rules.repair_graph(lowered.chain, expect=lowered.expect, facts=lowered.facts, max_edits=2)
    texts = {_words(lowered, repair): _source_edits(lowered, repair, Source(src)) for repair in found}
    call = "line 6, x.sum(axis=2, keepdims=True): keepdims True -> False"
    edits = texts[f"{call} and line 6: x.swapaxes(0, 1) in place of x"]
    assert edits is not None
    assert splice(src, edits) == _function(
        'x: F64["H T D"]) -> F64["T H"]', "return x.swapaxes(0, 1).sum(axis=2, keepdims=False)"
    )


@pytest.mark.parametrize(
    ("signature", "value"),
    [
        ('x: F64["N K"], s: F64["N"]) -> F64["N K"]', "x.T * s"),
        ('x: F64["N K"], s: F64["N"]) -> F64["N K"]', "x.transpose(1, 0) * s"),
        ('x: F64["N K"], s: F64["N"]) -> F64["K N"]', "x * s[:, None]"),
        ('x: F64["N"], y: F64["K"]) -> F64["K N"]', "x[:, None] - y"),
        ('x: F64["N D"], m: F64["N"]) -> F64["D N"]', "np.where(m[:, None] > 0, x, 0)"),
        ('x: F64["N K"]) -> F64["K N"]', "x / x.sum(axis=1, keepdims=True)"),
    ],
)
def test_one_call_at_the_return_comes_before_two_edits(signature: str, value: str) -> None:
    out, notes = _repaired(_function(signature, f"return {value}"))
    turned = value if value.startswith("np.") else f"({value})"
    assert out == _function(signature, f"return {turned}.swapaxes(0, 1)"), notes


@pytest.mark.parametrize(
    "body",
    [
        ["z = (x - x.mean(axis=1)) / x.std(axis=1)", "return z / z.max(axis=1)"],
        ["lo = x.min(axis=1)", "hi = x.max(axis=1)", "z = (x - lo) / (hi - lo)", "return z / z.sum(axis=1)"],
    ],
)
def test_no_two_calls_that_turn_a_reduction(body: list[str]) -> None:
    # Three `keepdims` are missing. `x.swapaxes(0, 1)`, and `z.swapaxes(0, 1)` at the end, fit: z.max is then over B.
    src = _function('x: F64["B N"]) -> F64["B N"]', *body)
    assert _repaired(src) == (src, [])


@pytest.mark.parametrize("call", ["x.sum(axis=0)", "np.sum(x, axis=0)", "x.argmax(axis=0)", "np.argmax(x, axis=0)"])
def test_the_operand_of_a_reduction(call: str) -> None:
    from numty_infer._repair import EdgeEdit, _lowered_functions, _operand_node

    ((_, lowered),) = _lowered_functions(_function('x: F64["H D B"]) -> F64["B H"]', f"return {call}"))
    found = lowered.rules.repair_graph(lowered.chain, expect=lowered.expect, facts=lowered.facts)
    operands = [_operand_node(lowered, edit) for repair in found for edit in repair.edits if isinstance(edit, EdgeEdit)]
    assert operands and all(isinstance(node, ast.Name) and node.id == "x" for node in operands)


@pytest.mark.parametrize(
    ("signature", "body"),
    [
        # `swapaxes(1, 1)` fits, and so does no call at all.
        ('x: F64["N K"]) -> F64["N K"]', ["return np.exp(x).swapaxes(0, 1) + x"]),
        # `x[..., None].sum(axis=-1)` fits and sums nothing.
        ('x: F64["N K"]) -> F64["N K"]', ["return x.sum(axis=-1)"]),
        # `x[:, None].max(axis=-3)` fits: it is the maximum over B.
        ('x: F64["B N"]) -> F64["B N"]', ["return x / x.max(axis=-3)"]),
        ('x: F64["B N"]) -> F64["B N"]', ["return x / np.sum(x, axis=2)"]),
    ],
)
def test_no_edit_that_does_nothing(signature: str, body: list[str]) -> None:
    out, notes = _repaired(_function(signature, *body))
    assert "swapaxes(1, 1)" not in out and "None" not in out, notes


@pytest.mark.parametrize(
    ("body", "change"),
    [
        # The local keeps the shape that its annotation states.
        (["s: F64[N] = x.sum(axis=1)", "return x / s"], ("x / s", "x / s[..., None]")),
        (['s: "F64[N]" = np.max(x, axis=1)', "return x - s"], ("x - s", "x - s[..., None]")),
        (["s: Row = x.sum(axis=1)", "return x / s"], ("x / s", "x / s[..., None]")),
        # The edit makes the annotation true, or does not touch the local.
        (['s: F64["N 1"] = x.sum(axis=1)', "return x / s"], ("axis=1", "axis=1, keepdims=True")),
        (['y: F64["N M"] = x * 2', "return y / x.sum(axis=1)"], ("axis=1", "axis=1, keepdims=True")),
        # An annotation without a shape.
        (["s: np.ndarray = x.sum(axis=1)", "return x / s"], ("axis=1", "axis=1, keepdims=True")),
        (["s = x.sum(axis=1)", "return x / s"], ("axis=1", "axis=1, keepdims=True")),
    ],
)
def test_annotated_locals(body: list[str], change: tuple[str, str], tmp_path: Path) -> None:
    names = "N = TypeVar('N', bound=int)\nRow = np.ndarray[tuple[N], np.dtype[np.float64]]\n"
    src = _function('x: F64["N M"]) -> F64["N M"]', *body).replace(
        "import F64\n", f"import F64\nfrom typing import TypeVar\n\n{names}"
    )
    out, _ = _repaired(src)
    assert out == src.replace(*change)
    scope: dict[str, Any] = {}
    exec(out, scope)
    assert scope["f"](np.ones((5, 4))).shape == (5, 4)
    path = tmp_path / "locals_after.py"
    path.write_text(out)
    checked = run_mypy(path)
    assert "[numty-names]" not in checked.stdout, checked.stdout
    assert "Row" in body[0] or checked.returncode == 0, checked.stdout


def test_guard_lines_and_methods() -> None:
    src = '''\
import numpy as np
from numty import F64


class Net:
    def scale(self, x: F64["B N"]) -> F64["B N"]:
        if x.shape[1] == 0:
            raise ValueError("no columns")
        return x / x.sum(1)

    def layer(self, x: F64["B N"]) -> F64["B N"]:
        return x @ self.w / x.sum(axis=1)
'''
    out, notes = _repaired(src)
    assert out == src.replace("x.sum(1)", "x.sum(1, keepdims=True)")
    assert notes == ["line 6: repaired Net.scale: line 9, x.sum(1): keepdims False -> True"]


@pytest.mark.parametrize(
    ("before", "after"),
    [("x @ x.T", "x.T @ x"), ("(x * 2) @ x.T / 3", "(x.T) @ (x * 2) / 3"), ("x * 2 @ x.T", "x.T @ (x * 2)")],
)
def test_the_factors_of_a_product_exchanged(before: str, after: str) -> None:
    src = _function('x: F64["N D"]) -> F64["D D"]', f"return {before}")
    out, _ = _repaired(src)
    assert out == src.replace(before, after)
    scope: dict[str, Any] = {}
    exec(out, scope)
    assert scope["f"](np.ones((5, 4))).shape == (4, 4)


def test_a_size_that_depends_on_the_values() -> None:
    src = _function('x: F64["N K"]) -> F64["N K"]', "return x[np.flatnonzero(x)] / x.sum(axis=1)")
    assert _repaired(src) == (src, [])


def test_a_name_defined_twice() -> None:
    right = _function('x: F64["B N"]) -> F64["B N"]', "return x / x.sum(axis=1, keepdims=True)")
    second = _function('x: F64["B N 4"]) -> F64["B N"]', "return x / x.sum(axis=(1))").split("\n", 2)[2]
    src = right + second
    assert _repaired(src)[0] == src


def test_repairs_come_before_guards() -> None:
    src = _function('x: F64["B N"]) -> F64["B N"]', "return x / x.sum(axis=1)")
    out, _ = codemod_source(src, repairs=True, guards=True)
    assert "keepdims=True" in out and "raise ValueError" not in out


TORCH = '''\
import torch
import torch.nn.functional as F

from numty.torch import F32


def normalize(x: F32["B N"]) -> F32["B N"]:
    e = torch.exp(x)
    return e / e.sum(dim=-1)


def scores(x: F32["N D"], w: F32["K D"]) -> F32["N K"]:
    return F.relu(x) @ w


def last(x: F32["B C H W"]) -> F32["B H W C"]:
    return x.permute(0, 2, 1, 3)


def pair(x: F32["B N"]) -> F32["B N"]:
    return x / x.max(dim=1)


def positional(x: F32["B N"]) -> F32["B N"]:
    return x / x.sum(1, True)


def batched(x: F32["B N D"], w: F32["B K D"]) -> F32["B N K"]:
    return torch.bmm(x, w)


def one_matrix(x: F32["B N D"], w: F32["K D"]) -> F32["B N K"]:
    return torch.bmm(x, w)
'''


def test_torch_words(tmp_path: Path) -> None:
    out, notes = _repaired(TORCH)
    assert out == (
        TORCH.replace("e.sum(dim=-1)", "e.sum(dim=-1, keepdim=True)")
        .replace("F.relu(x) @ w", "F.relu(x) @ w.transpose(0, 1)")
        .replace("x.permute(0, 2, 1, 3)", "x.permute(0, 2, 3, 1)")
        .replace("torch.bmm(x, w)", "torch.bmm(x, w.transpose(1, 2))", 1)
    )
    assert len(notes) == 4
    if importlib.util.find_spec("torch") is None:
        return
    path = tmp_path / "repairs_torch.py"
    path.write_text(out.split("def pair")[0] + (
        'print(normalize(torch.ones(2, 3)).shape, scores(torch.ones(2, 3), torch.ones(4, 3)).shape,\n'
        '      last(torch.ones(2, 3, 4, 5)).shape)\n'
    ))
    result = run_mypy(path, flags=FLAGS)
    assert result.returncode == 0, result.stdout
    run = subprocess.run(
        [sys.executable, str(path)], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(ROOT)}
    )
    assert run.stdout == "torch.Size([2, 3]) torch.Size([2, 4]) torch.Size([2, 4, 5, 3])\n", run.stderr


@pytest.mark.parametrize(
    ("last", "repaired"),
    [("z.view", False), ("z.reshape", True), ("z.contiguous().view", True), ("z.clone().view", False)],
)
def test_no_transpose_before_a_view(last: str, repaired: bool) -> None:
    src = (
        "import torch\nfrom numty.torch import F32\n\n\n"
        'def f(x: F32["B N M"], y: F32["B M N"]) -> F32["B N*M"]:\n'
        "    z = y - x\n"
        f"    return {last}(x.shape[0], -1)\n"
    )
    out, notes = _repaired(src)
    assert out == (src.replace("y - x", "y.transpose(1, 2) - x") if repaired else src)
    assert len(notes) == repaired


@pytest.mark.parametrize(
    ("value", "repaired"),
    [
        ("x[:, :, 4:].transpose(1, 2) / 255.0", False),
        ("x[:, :, 4:]", False),
        ("x[:, :, 4:] / 255.0", True),
    ],
)
def test_a_view_that_was_there_before(value: str, repaired: bool) -> None:
    src = (
        "import torch\nfrom numty.torch import F64\n\n\n"
        'def f(x: F64["B N 8"], w: F64["K N*4"]) -> F64["B K"]:\n'
        f"    h = {value}\n"
        "    v = h.view(x.shape[0], x.shape[1] * 4)\n"
        "    return v @ w\n"
    )
    out, _ = _repaired(src)
    assert (out == src.replace("@ w", "@ w.transpose(0, 1)")) is repaired
    assert (out == src) is not repaired


@pytest.mark.parametrize(("function", "repaired"), [("softmax", True), ("relu", False)])
def test_a_view_of_a_new_tensor(function: str, repaired: bool) -> None:
    """`softmax` gives a contiguous tensor for a transposed one, and `relu` does not."""
    src = (
        "import torch\nfrom numty.torch import F64\n\n\n"
        'def f(x: F64["B D N"], w: F64["K D"]) -> F64["B*N K"]:\n'
        f"    h = torch.{function}(x.transpose(1, 2){', dim=-1' if repaired else ''})\n"
        "    v = h.view(x.shape[0] * x.shape[2], x.shape[1])\n"
        "    return v @ w\n"
    )
    out, _ = _repaired(src)
    assert out == (src.replace("@ w", "@ w.transpose(0, 1)") if repaired else src)


def test_an_axis_the_array_does_not_have() -> None:
    src = _function('x: F64["N D"], w: F64["K D"]) -> F64["N K"]', "return x @ w.swapaxes(2, 1)")
    out, notes = _repaired(src)
    assert out == src.replace("(2, 1)", "(0, 1)")
    assert notes == ["line 5: repaired f: line 6, w.swapaxes(2, 1): first axis 2 -> 0"]


@pytest.mark.parametrize(
    ("module", "imports", "head"),
    [("jax", "import jax.numpy as xp", "numty.jax"), ("mlx", "import mlx.core as xp", "numty.mlx")],
)
def test_jax_and_mlx_words(module: str, imports: str, head: str, tmp_path: Path) -> None:
    src = f'''\
{imports}

from {head} import F32


def normalize(x: F32["B N"]) -> F32["B N"]:
    return x / x.sum(axis=-1)


def scores(x: F32["N D"], w: F32["K D"]) -> F32["N K"]:
    return x @ w
'''
    out, notes = _repaired(src)
    assert len(notes) == 2
    assert out == src.replace("axis=-1)", "axis=-1, keepdims=True)").replace("x @ w", "x @ w.swapaxes(0, 1)")
    if importlib.util.find_spec(module) is None:
        return
    path = tmp_path / f"repairs_{module}.py"
    path.write_text(out + (
        "\n\nprint(tuple(normalize(xp.ones((2, 3))).shape), tuple(scores(xp.ones((2, 3)), xp.ones((4, 3))).shape))\n"
    ))
    run = subprocess.run(
        [sys.executable, str(path)], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(ROOT)}
    )
    assert run.stdout == "(2, 3) (2, 4)\n", run.stderr


def test_array_api_words() -> None:
    """The standard's arrays have no `reshape` or `transpose`: the edit calls the function's own namespace."""
    source = """\
from numty.array_api import F64, Namespace

def turned(ns: Namespace, x: F64["n k p"]) -> F64["k p n"]:
    y = x * 2
    return y

def merged(xp: Namespace, x: F64["n k p"]) -> F64["n k*p"]:
    return x * 2

def flat(xp: Namespace, x: F64["n k 1"]) -> F64["n k"]:
    return xp.exp(x)

def centred(xp: Namespace, x: F64["n k"]) -> F64["n k"]:
    return x - xp.mean(x, axis=1)

def nameless(x: F64["n k p"]) -> F64["k p n"]:
    return x * 2
"""
    text, _ = _repaired(source)
    returned = [line.strip() for line in text.splitlines() if line.startswith("    return")]
    assert returned == [
        "return ns.permute_dims(y, (1, 2, 0))",
        "return xp.reshape((x * 2), (x.shape[0], -1))",
        "return xp.squeeze(xp.exp(x), axis=2)",
        "return x - xp.mean(x, axis=1, keepdims=True)",
        "return x * 2",
    ], text


def test_command_line(tmp_path: Path) -> None:
    path = tmp_path / "model.py"
    path.write_text(_function('x: F64["B N"]) -> F64["B N"]', "return x / x.sum(axis=1)"))
    before = path.read_text()
    run = subprocess.run(
        [sys.executable, "-m", "numty_codmod", "--repairs", str(path)], capture_output=True, text=True, cwd=ROOT
    )
    assert run.returncode == 0
    assert "x.sum(axis=1, keepdims=True)" in run.stdout
    assert run.stderr == f"{path}: line 5: repaired f: line 6, x.sum(axis=1): keepdims False -> True\n"
    assert path.read_text() == before


def test_every_repair_is_read_again() -> None:
    # An edit is kept only when the changed function fits, so what is
    # returned for a source has nothing left to repair in it.
    for repair in repairs_for_source(BROKEN):
        assert repair.edits and not repair.skipped


@pytest.mark.parametrize("name", ["static_ok.py", "own_size_bindings.py", "repeat_counts.py"])
def test_correct_modules_are_left_alone(name: str) -> None:
    src = (ROOT / "tests" / "fixtures" / name).read_text()
    assert _repaired(src) == (src, [])


@pytest.mark.parametrize(
    ("signature", "body", "after"),
    [
        # What was merged is cut where it was joined.
        ('x: F64["N M"]) -> F64["N M"]', ["return x.ravel()"], ".reshape((x.shape[0], x.shape[1]))"),
        (
            'x: F64["B H T D"]) -> F64["B T H D"]',
            ["y = x.reshape(-1, x.shape[2], x.shape[3])", "return y * 2"],
            ".reshape((x.shape[0], x.shape[1], x.shape[2], x.shape[3])).swapaxes(1, 2)",
        ),
        # The sums still run over all of `N*M`.
        (
            'x: F64["K N M"]) -> F64["N M K"]',
            ["return np.cumsum(x.reshape(x.shape[0], -1), axis=1)"],
            ".reshape((x.shape[0], x.shape[1], x.shape[2])).transpose(1, 2, 0)",
        ),
        # A guard on the values or on the rank says nothing of the sizes.
        (
            'x: F64["N K"], e: float) -> F64["K N"]',
            ["assert x.ndim == 2 and np.isfinite(x).all() and (x > 0).all()", "return x"],
            ".swapaxes(0, 1)",
        ),
        (
            'x: F64["N K"], e: float) -> F64["K N"]',
            ["if not isinstance(x, np.ndarray) or e <= 0:", "    raise ValueError", "return x"],
            ".swapaxes(0, 1)",
        ),
    ],
)
def test_the_values_keep_their_places(signature: str, body: list[str], after: str) -> None:
    src = _function(signature, *body)
    out, _ = _repaired(src)
    returned = body[-1].removeprefix("return ")
    fixed = returned if returned.isidentifier() or returned.endswith(")") else f"({returned})"
    assert out == src.replace(body[-1], f"return {fixed}{after}")


@pytest.mark.parametrize(
    ("signature", "before", "after"),
    [
        ('x: F64["B N"]) -> F64["N B"]', "x.transpose(0, 1)", "x.transpose(1, 0)"),
        ('x: F64["B N M"]) -> F64["M N B"]', "x.transpose((0, 2, 1))", "x.transpose((2, 1, 0))"),
        ('x: F64["B N"]) -> F64["N B"]', "np.transpose(x, (0, 1))", "np.transpose(x, (1, 0))"),
        ('x: F64["B N"]) -> F64["N B"]', "np.transpose(x, axes=(0, 1))", "np.transpose(x, axes=(1, 0))"),
    ],
)
def test_no_axes_is_the_reversed_order(signature: str, before: str, after: str) -> None:
    src = _function(signature, f"return {before}")
    assert _repaired(src)[0] == src.replace(before, after)


def test_eight_axes_take_no_longer() -> None:
    src = _function(
        'x: F64["A B C D E K M N"], y: F64["N M K E D C B A"]) -> F64["N M K E D C B A"]',
        "z = x * 2", "return z + y + y * y",
    )
    start = time.process_time()
    out, _ = _repaired(src)
    assert out == src.replace("return z", "return z.transpose(7, 6, 5, 4, 3, 2, 1, 0)")
    assert time.process_time() - start < 5  # 30 seconds before shaperules 0.20.1

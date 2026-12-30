"""An operand is checked once for each state of the names in it (numty_plugin/_memo.py).

Two sides of one promise: a chain of operators over a conditional
expression costs a few calls for each operator, and an operand whose
names are narrowed or bound again between two uses is still read anew.
"""
import re
from pathlib import Path
from typing import Any

import pytest
from mypy import api

import numty_plugin._bindings as bindings
import numty_plugin._hooks as hooks
import numty_plugin._matmul as matmul
import numty_plugin._memo as memo
import numty_plugin._returns as returns
import numty_plugin._unions as unions
from tests._mypy_cache import default_numpy_seed, ensure_seeded_dir, flags_digest, get_seed_cache

ROOT = Path(__file__).resolve().parent.parent

CHAINS = '''\
import numpy as np

from numty import F64


def lin(x: F64["a b"], w: F64["b c"]) -> F64["a c"]:
    return x @ w


def f(x: F64["n d"], y: F64["n d"], w: F64["d d"], c: bool) -> None:
    reveal_type({0})
'''


def _mypy(path: Path, cache: Path, *flags: str) -> str:
    seed = (
        get_seed_cache(f"memo-{flags_digest(flags)}", flags=flags)
        if flags
        else default_numpy_seed()
    )
    ensure_seeded_dir(cache, seed)
    out, err, _ = api.run([str(path), "--config-file", str(ROOT / "mypy.ini"), "--cache-dir", str(cache), *flags])
    assert not err, err
    return out.replace(str(path), "case.py")


@pytest.mark.parametrize(
    ("short", "long", "flags"),
    [
        ("((x if c else y) - 1.0) / 2.0", "((((x if c else y) - 1.0) / 2.0 * 3.0 + y) / 2.0 - 1.0) * 5.0 + y", []),
        ("lin(lin(x if c else y, w), w)", "lin(lin(lin(lin(lin(lin(x if c else y, w), w), w), w), w), w)", []),
        (
            "np.array([r * 2.0 for r in x]) * 3.0",
            "((np.array([r * 2.0 for r in x]) * 3.0 + 1.0) / 2.0 - 1.0) * 5.0 + 1.0",
            ["--allow-redefinition"],
        ),
    ],
    ids=["operators", "calls", "comprehension"],
)
def test_a_chain_costs_a_few_calls_for_each_level(
    short: str, long: str, flags: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The long chain has two to three times the levels of the short one: the calls must not multiply."""
    calls = 0
    real = memo.expression_type

    def counted(checker: Any, expr: Any) -> Any:
        nonlocal calls
        calls += 1
        assert calls < 5000, "the operands of a chain are checked again at each level"
        return real(checker, expr)

    for module in ("_errors", "_callbind", "_callsite", "_hooks", "_types"):
        monkeypatch.setattr(f"numty_plugin.{module}.expression_type", counted)
    found = []
    for name, chain in (("short", short), ("long", long)):
        calls = 0
        path = tmp_path / f"{name}.py"
        path.write_text(CHAINS.replace("{0}", chain))
        out = _mypy(path, tmp_path / "cache", *flags)
        assert "Revealed type is" in out and "error" not in out, out
        found.append(calls)
    assert 0 < found[1] < 12 * found[0], found


LONG = {
    "module": "mask{i} = x > {i}\nkept{i} = y[mask{i}]\n",
    "function": "    mask{i} = x > {i}\n    kept{i} = y[mask{i}]\n",
    "functions": "def sums{i}(x: F64[50], y: F64[50, 3]) -> F64[3]:\n    kept = y[x > {i}]\n    return kept.sum(0)\n\n",
}


@pytest.mark.parametrize("kind", list(LONG))
def test_a_statement_is_not_read_again_for_each_array(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file five times as long has about five times the work, not twenty-five times."""
    calls = 0

    def counted(real: Any) -> Any:
        def call(*args: Any) -> Any:
            nonlocal calls
            calls += 1
            return real(*args)

        return call

    monkeypatch.setattr(bindings, "_nested_bodies", counted(bindings._nested_bodies))
    monkeypatch.setattr(returns, "_bound_names", counted(returns._bound_names))
    monkeypatch.setattr(returns, "_return_positions_with_len", counted(returns._return_positions_with_len))
    head = "import numpy as np\n\nfrom numty import F64\n\nx: F64[50] = np.zeros(50)\ny = np.zeros((50, 3))\n"
    head += "\n\ndef long(x: F64[50], y: F64[50, 3]) -> None:\n" if kind == "function" else ""
    found = []
    for size in (1, 20, 100):  # the first one also reads numpy
        calls = 0
        path = tmp_path / f"long{size}.py"
        path.write_text(head + "".join(LONG[kind].format(i=i) for i in range(size)))
        assert "Success" in _mypy(path, tmp_path / "cache")
        found.append(calls)
    assert 0 < found[2] < 8 * found[1], found


NESTED = """\
import numpy as np

from numty import F64


def product(a: F64["n n"], b: F64["n n"], c: F64["n m"]) -> F64["n m"]:
    return {0}
"""


def test_nested_dot_calls_are_solved_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """mypy checks a nested call for each overload of each call around it; the answer for it is kept."""
    calls = 0
    real = matmul._solve_dot

    def counted(*args: Any) -> Any:
        nonlocal calls
        calls += 1
        return real(*args)

    monkeypatch.setattr(matmul, "_solve_dot", counted)
    path = tmp_path / "nested.py"
    path.write_text(NESTED.replace("{0}", "np.dot(np.dot(np.dot(a, b), b), c)"))
    out = _mypy(path, tmp_path / "cache")
    assert "Success" in out, out
    assert 3 <= calls <= 9, calls
    path.write_text(NESTED.replace("{0}", "np.dot(np.dot(np.dot(a, c), b), c)"))
    out = _mypy(path, tmp_path / "cache")
    assert out.count("error:") == 1 and ":7: error:" in out and "matmul inner dimensions" in out, out


NARROWED = '''\
import numpy as np

from numty import F64


def conditional(x: F64[3, 4], m: F64[4] | None, c: bool) -> None:
    reveal_type(((m if m is not None else x) - 1.0) * 2.0)
    reveal_type(((x[0] if c else x[1]) - 1.0) * x)
    reveal_type(m is not None and (m * 2.0) + x)
    reveal_type(m is None or (m * 2.0) + x[0])


def walrus(x: F64[3, 4], y: F64[4]) -> None:
    reveal_type((w := x) * 2.0 + w)
    reveal_type(((v := x[:, 0]) + 1.0) * (v := x[:, 1]) + v)


def comprehension(xs: list[F64[4]], x: F64[3, 5]) -> None:
    reveal_type([r * 2.0 + r for r in x][0] * 3.0)
    reveal_type([r * 2.0 + r for r in xs][0] * 3.0)
    reveal_type(np.stack([(r if r.sum() > 0 else -r) * 2.0 for r in x]))


def in_lambda(x: F64[3, 4], y: F64[4]) -> None:
    reveal_type((lambda r: r * 2.0 + r)(x) + 1.0)
    reveal_type((lambda r: r * 2.0 + r)(y) + 1.0)


def bound_later(x: F64[3, 4], c: bool) -> None:
    b = None
    if c:
        b = x
    reveal_type((b if b is not None else x[0]) * 2.0)
    parts = []
    parts.append((x if c else x + 1.0) * 2.0)
    reveal_type(parts[0] * (parts[0] if c else x))


def wrong(x: F64[3, 4], y: F64[3, 4], z: F64[5, 4], c: bool) -> None:
    ((x if c else y) - 1.0) + z
    ((x if c else y) - z) * 2.0
'''
REDEFINED = '''\
from numty import F64


def loop(x: F64[3, 4], y: F64[4], c: bool) -> None:
    a = x
    for _ in range(3):
        reveal_type((a if c else a * 2.0) * 3.0)
        a = a.sum(axis=0)
        reveal_type((a if c else a * 2.0) * 3.0)
        a = x
    a = y
    reveal_type((a if c else a * 2.0) * 3.0)
    reveal_type((a := x) * 2.0 + a * 3.0)
'''
# Without a cache each operator costs ten times its operand: one operator each.
ONE_OPERATOR = '''

def once(x: F64[3, 4], m: F64[4] | None, xs: list[F64[4]], c: bool) -> None:
    reveal_type((m if m is not None else x) - 1.0)
    reveal_type(m is not None and m * 2.0)
    reveal_type((w := x) * w)
    reveal_type([r * 2.0 for r in xs][0] * [r * 2.0 for r in x][0])
    reveal_type((lambda r: r * 2.0)(x) + 1.0)
    b = None
    if c:
        b = x
    reveal_type((b if b is not None else x[0]) * 2.0)
'''


def _short(out: str) -> list[str]:
    """`line: sizes of each array` for a revealed type, `line: message` for an error."""
    short = []
    for text in out.splitlines():
        head = re.match(r"case\.py:(\d+): (note|error): (.*)", text)
        if head is None:
            continue
        line, kind, said = head.groups()
        if kind == "error":
            short.append(f"{line}: {said}")
        elif said.startswith("Revealed"):
            shapes = re.findall(r"ndarray\[tuple\[((?:[^][]|\[[^]]*\])*)\]", said)
            rest = "".join(re.findall(r"Literal\[(?:True|False)\] \| ", said))
            short.append(f"{line}: {rest}" + " | ".join(re.sub(r"Literal\[(\d+)\]", r"\1", s) for s in shapes))
    return short


def test_an_operand_is_read_in_the_state_it_stands_in(tmp_path: Path) -> None:
    path = tmp_path / "narrowed.py"
    path.write_text(NARROWED)
    clash = "broadcast shapes disagree at trailing axis 1: 3 vs 5 (shapes (3, 4) vs (5, 4))  [numty-broadcast]"
    assert _short(_mypy(path, tmp_path / "cache")) == [
        "7: 4 | 3, 4",
        "8: 3, 4",
        "9: Literal[False] | 3, 4",
        "10: Literal[True] | 4",
        "14: 3, 4",
        "15: 3",
        "19: 5",
        "20: 4",
        "21: 3, 5",
        "25: 3, 4",
        "26: 4",
        "33: 3, 4 | 4",
        "36: 3, 4",
        f"40: {clash}",
        f"41: {clash}",
    ]
    path = tmp_path / "redefined.py"
    path.write_text(REDEFINED)
    assert _short(_mypy(path, tmp_path / "cache", "--allow-redefinition")) == [
        "7: 3, 4", "9: 4", "12: 4", "13: 3, 4",
    ]


def test_the_types_are_those_of_a_run_that_keeps_nothing(tmp_path: Path) -> None:
    path = tmp_path / "case.py"
    path.write_text(REDEFINED + ONE_OPERATOR)
    kept = _mypy(path, tmp_path / "kept", "--allow-redefinition")
    anew = _mypy(path, tmp_path / "anew", "--allow-redefinition", "--disable-expression-cache")
    assert kept == anew
    assert hooks.expression_type is memo.expression_type


NEVILLE = '''\
from typing import TypeVar

from numty import F64

N = TypeVar("N", bound=int)


def neville(x: F64[N], y: F64[N], t: float) -> float:
    p = y
    for k in range(1, len(x)):
        p = ((t - x[k:]) * p[:-1] + (x[:-k] - t) * p[1:]) / (x[:-k] - x[k:])
    return float(p[0])
'''


def test_a_pair_of_members_is_asked_once_in_a_statement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[str] = []
    real = unions._find_shape_clash

    def counted(left: Any, right: Any, matmul: bool) -> str | None:
        asked.append(f"{left} {right}")
        return real(left, right, matmul)

    monkeypatch.setattr(unions, "_find_shape_clash", counted)
    path = tmp_path / "neville.py"
    path.write_text(NEVILLE)
    assert "Success" in _mypy(path, tmp_path / "cache", "--allow-redefinition")
    # The statement is checked a few times, in each pass over the loop.
    assert 0 < len(asked) < 8 * len(set(asked)), (len(asked), len(set(asked)))

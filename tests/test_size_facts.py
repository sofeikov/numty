"""Size tests in `if` and `assert` as facts for the rules (issue 596)."""
import ast
import itertools
import random
import re
import textwrap
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import shaperules as sr
from mypy import api

from numty_infer._chains import lower_function
from numty_infer._dialects import aliases_of_module
from tests._mypy_cache import default_numpy_seed, ensure_seeded_dir
from tests.test_static import FIXTURES, ROOT, _errors_by_line, _run_fixture, reveals_by_line, run_mypy

_F64 = "numpy.dtype[numpy.float64]"


def _marked(name: str) -> dict[int, str]:
    """The word after `# E:` on each line of a fixture that has one."""
    lines = (FIXTURES / name).read_text().splitlines()
    return {i: found[1] for i, line in enumerate(lines, 1) if (found := re.search(r"# E: (\w+)", line))}


def test_a_size_test_settles_a_call() -> None:
    result = run_mypy(FIXTURES / "size_facts_ok.py")
    assert result.returncode == 0, result.stdout
    shapes = [text.removeprefix('"numpy.ndarray[tuple[').removesuffix(f'], {_F64}]"') for _, text in
              sorted(reveals_by_line(result).items())]
    assert shapes == [
        "N", "M+N, K", "Literal[2], N, K", "D//4, Literal[4]", "N, D//4, Literal[4]", "N, H, K", "Literal[4]", "K",
        "N, D", "N",
    ], result.stdout


def test_a_size_test_proves_an_error() -> None:
    result = run_mypy(FIXTURES / "bad_size_facts.py")
    errors = _errors_by_line(result)
    marked = _marked("bad_size_facts.py")
    assert sorted(errors) == sorted(marked), result.stdout
    for line, messages in errors.items():
        # One report a line: mypy's own check is not failed beside it.
        assert len(messages) == 1 and f"[numty-{marked[line]}]" in messages[0], messages
    assert "matmul inner dimensions disagree: N vs M given the size test above" in result.stdout


def test_a_size_that_stops_at_zero_proves_less() -> None:
    result = run_mypy(FIXTURES / "size_facts_slices.py")
    errors = _errors_by_line(result)
    marked = _marked("size_facts_slices.py")
    assert sorted(errors) == sorted(marked), result.stdout
    for line, messages in errors.items():
        assert len(messages) == 1 and f"[numty-{marked[line]}]" in messages[0], messages
    assert "numty internal error" not in result.stdout


def test_a_size_test_settles_a_max_and_a_min() -> None:
    # `min(M, N)` after `if n < m: raise` was two different sizes against `M`.
    result = run_mypy(FIXTURES / "size_facts_extremes.py")
    errors = _errors_by_line(result)
    marked = re.findall(r"# E: (\S+)", (FIXTURES / "size_facts_extremes.py").read_text())
    assert [found[0].rsplit("[")[-1][:-1].removeprefix("numty-") for _, found in sorted(errors.items())] == marked, (
        result.stdout
    )
    assert sorted(errors) == sorted(_marked("size_facts_extremes.py")), result.stdout
    assert _run_fixture("size_facts_extremes.py") == ["ok"]


def test_a_size_test_in_an_expression_holds_for_what_runs_after_it() -> None:
    # Only the tests of `if` and `assert` were read.
    result = run_mypy(FIXTURES / "size_facts_expressions.py")
    errors = _errors_by_line(result)
    marked = _marked("size_facts_expressions.py")
    assert sorted(errors) == sorted(marked), result.stdout
    for line, messages in errors.items():
        assert len(messages) == 1 and f"[numty-{marked[line]}]" in messages[0], messages
    assert _run_fixture("size_facts_expressions.py") == ["ok"]


def test_torch_keeps_an_axis_that_is_not_one(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    path = tmp_path / "torch_squeeze.py"
    path.write_text(
        "from numty.torch import F32\n"
        'def f(x: F32["N K"]) -> F32["N K"]:\n'
        "    if x.shape[0] > 1:\n"
        "        reveal_type(x.squeeze(0))\n"
        "        return x.squeeze(0)\n"
        "    return x\n"
    )
    result = run_mypy(path)
    assert result.returncode == 0, result.stdout
    assert "Tensor[tuple[N, K]" in result.stdout, result.stdout


def test_facts_are_read_once_for_each_place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 60 asserts and 60 results: each place used to read every test before it for every hook.
    from numty_plugin import _guards

    lines = ["import numpy as np", "def f() -> None:"]
    for i in range(60):
        lines += [f"    a{i} = np.ones((3, 4)) @ np.ones((4, 3))", f"    assert a{i}.shape == (3, 3)"]
    path = tmp_path / "many.py"
    path.write_text("\n".join(lines) + "\n")
    reads = 0
    read = _guards._read_facts

    def counted(ctx: Any) -> sr.Facts:
        nonlocal reads
        reads += 1
        return read(ctx)

    monkeypatch.setattr(_guards, "_read_facts", counted)
    ensure_seeded_dir(tmp_path / "cache", default_numpy_seed())
    out, err, _ = api.run([str(path), "--config-file", str(ROOT / "mypy.ini"), "--cache-dir", str(tmp_path / "cache")])
    assert "Success" in out, out + err
    assert reads <= 60, reads


def _facts(test: str) -> sr.Facts:
    body = ["a, b = x.shape", "c, d = y.shape", test, "return x + y"]
    source = "import numpy as np\n\ndef f(x, y):\n" + textwrap.indent("\n".join(body), "    ") + "\n"
    tree = ast.parse(source)
    fn = tree.body[-1]
    assert isinstance(fn, ast.FunctionDef)
    chain, _ = lower_function(fn, "f", aliases_of_module(tree), {})
    assert chain is not None
    return chain.facts


def test_infer_keeps_two_sizes_that_differ() -> None:
    want = sr.Facts().not_equal("x__0", "y__0")
    assert _facts("assert a != c") == want
    assert _facts("if a == c: raise ValueError") == want


# Tests and calls over `x: F64[A, B]` and `y: F64[C, D]` and their slices `p`
# and `q`, whose sizes `A-1` and `C-2` stop at 0, checked in one run
# of mypy and then run at every size from 0 to 3 that the test lets through.
_ATOMS = (
    "a == c", "a != c", "b == c", "b != c", "b == d", "b != d", "a == 1", "a != 1", "c == 1", "a >= 2", "c > 1",
    "b < 3", "b == 2", "d == 2", "b % 2 == 0", "not b % 2", "b == c * d", "a + 1 == c", "0 < a < 3", "a == b == c",
    "x.shape == y.shape", "y.shape == (a, 2)", "b", "not a", "len(x) == len(y)", "2 * a == b", "c <= a", "d >= b",
    "a < 2", "len(p) == 0", "p.shape[0] == 1", "q.shape[0] != 0", "len(q) == len(p)", "p.shape == q.shape", "c == 0",
)
_CALLS = (
    "x + y", "x * y[0]", "x @ y", "x @ y.T", "np.concatenate([x, y])", "np.stack([x, y])", "x.squeeze(0)",
    "x.squeeze()", "x.reshape(a, -1, 2)", "x.reshape(-1, 2)", "x.reshape(c, d)", "x.reshape(a, c, d)",
    "x.reshape(a, c, -1)", "np.broadcast_to(x, (c, d))", "np.where(x > 0, x, y)", "np.vecdot(x, y)",
    "np.hstack([x, y])", "x[0] + y[:, 0]", "p + q", "p @ q.T", "p.T @ y", "np.stack([p, q])", "p.squeeze(0)",
    "p.T @ np.ones(1)", "np.zeros(min(a, c)) + y[:, 0]", "np.zeros(max(a, c)) + x[:, 0]", "np.zeros(min(a, 2)) @ y",
)
_FORMS = (
    "if {t}:\n    {c}", "assert {t}\n{c}", "if not ({t}):\n    raise SystemExit\n{c}",
    "if {t}:\n    raise SystemExit\nelse:\n    {c}",
    "r = {e} if {t} else exit(); reveal_type(r)", "r = exit() if not ({t}) else {e}; reveal_type(r)",
)


def _guarded_cases(count: int, seed: int) -> list[tuple[str, str]]:
    """(the test, the source of the body) of random guarded calls, each call as `r = ...`."""
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        parts = rng.sample(_ATOMS, rng.choice((1, 1, 2, 3)))
        test = rng.choice((" and ", " and ", " or ")).join(f"({part})" for part in parts)
        call = rng.choice(_CALLS)
        out.append((test, rng.choice(_FORMS).format(t=test, c=f"r = {call}; reveal_type(r)", e=call)))
    return out


def test_guarded_calls_agree_with_numpy(tmp_path: Path) -> None:
    cases = _guarded_cases(480, seed=596)
    head = (
        "from typing import TypeVar\nimport numpy as np\nfrom numty import F64\n"
        + "".join(f'{n} = TypeVar("{n}", bound=int)\n' for n in "ABCD")
    )
    bodies = ["a, b = x.shape\nc, d = y.shape\np, q = x[1:], y[2:]\n" + body for _, body in cases]
    source, at = head, []
    for i, body in enumerate(bodies):
        text = f"def f{i}(x: F64[A, B], y: F64[C, D]) -> None:\n" + textwrap.indent(body, "    ") + "\n"
        at.append(source.count("\n") + 1 + text[: text.index("r = ")].count("\n"))
        source += text
    path = tmp_path / "guarded.py"
    path.write_text(source)
    result = run_mypy(path)
    errors, reveals = _errors_by_line(result), reveals_by_line(result)
    refused = settled = 0
    for (test, _), body, line in zip(cases, bodies, at):
        code = compile(body.replace("; reveal_type(r)", ""), "case", "exec")
        shapes: dict[tuple[int, ...], tuple[int, ...] | None] = {}
        for sizes in itertools.product(range(4), repeat=4):
            env: dict[str, Any] = {"np": np, "x": np.zeros(sizes[:2]), "y": np.zeros(sizes[2:])}
            try:
                exec(code, env)
            except (SystemExit, AssertionError):
                continue
            except (ValueError, IndexError):
                shapes[sizes] = None
                continue
            if "r" in env:
                shapes[sizes] = np.shape(env["r"])
        found = [m for m in errors.get(line, []) if "[numty-shape]" in m or "[numty-broadcast]" in m]
        if found:
            refused += 1
            # A reshape may still move an empty array.
            wrong = [s for s, shape in shapes.items() if shape is not None and ("reshape" not in body or all(s))]
            assert not wrong, f"{body}\n{found}\nruns at {wrong[:3]}"
        text = reveals.get(line, "")
        inner = re.fullmatch(r'"numpy\.ndarray\[tuple\[(.*)\], numpy\.dtype\[.*\]\]"', text)
        if found or inner is None or "..." in inner[1]:
            continue
        dims = [part.strip() for part in re.split(r", (?![^()]*\))", inner[1])]
        settled += 1
        for sizes, shape in shapes.items():
            if shape is None or not all(sizes):
                continue
            values = dict(zip("ABCD", sizes))
            if "squeeze()" in body and 1 in sizes[:2]:
                continue  # A named size with no test on it is kept (issue 351).
            assert len(dims) == len(shape), f"{body}\n{text}\n{sizes} -> {shape}"
            for dim, size in zip(dims, shape):
                expr = re.sub(r"Literal\[(\d+)\]", r"\1", dim)
                if "?" in expr or expr in ("Any", "builtins.int"):
                    continue
                assert max(eval(expr, {}, values), 0) == size, f"{test}\n{body}\n{text}\n{sizes} -> {shape}"
    assert refused >= 8 and settled >= 150, (refused, settled)

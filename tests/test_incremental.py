"""Incremental-cache parity: a warm re-check matches a cold run (issue #42)."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

LIBMOD = '''\
from typing import Generic, TypeVar

import numpy as np

from numty import F64, batch, hid, inp

n = TypeVar("n", bound=int)
m = TypeVar("m", bound=int)
N = TypeVar("N", bound=int)


def tr(x: F64["n m"]) -> F64["m n"]:
    return x.T


def lin(x: F64["batch inp"], w: F64["inp hid"]) -> F64["batch hid"]:
    return x @ w


def mm(x: F64["a b"], y: F64["b c"]) -> F64["a c"]:
    return np.matmul(x, y)


class Padded(Generic[N]):
    def __init__(self, v: F64[N]):
        self.p = np.pad(v, 1)
        self.q = np.pad(v, 1)
'''

USEMOD = '''\
from typing import TYPE_CHECKING

import numpy as np

from libmod import Padded, lin, mm, tr

if TYPE_CHECKING:
    from typing import reveal_type
else:
    def reveal_type(x):
        print("runtime:", getattr(x, "shape", type(x).__name__))
        return x

reveal_type(tr(np.zeros((2, 5))))
reveal_type(lin(np.zeros((5, 4)), np.zeros((4, 3))))
reveal_type(mm(np.zeros((2, 3)), np.zeros((3, 4))))
try:
    reveal_type(mm(np.zeros((2, 4)), np.zeros((5, 3))))
except ValueError:
    print("runtime: ValueError")
c = Padded(np.zeros(4))
reveal_type(c.p + c.q)
'''


def _run_mypy(cwd: Path, cache: Path) -> "subprocess.CompletedProcess[str]":
    env = {**os.environ, "PYTHONPATH": str(ROOT), "MYPYPATH": str(ROOT)}
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "mypy",
            "--config-file",
            str(ROOT / "mypy.ini"),
            "--cache-dir",
            str(cache),
            "usemod.py",
        ],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_warm_matches_cold() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "libmod.py").write_text(LIBMOD)
        (work / "usemod.py").write_text(USEMOD)
        cache = work / "cache"

        cold = _run_mypy(work, cache)
        # Touch only the caller: the callee is served from the cache.
        with open(work / "usemod.py", "a") as fh:
            fh.write("# edit\n")
        warm = _run_mypy(work, cache)

        assert cold.stdout == warm.stdout, (
            f"--- cold ---\n{cold.stdout}\n--- warm ---\n{warm.stdout}"
        )
        # The real shape bug is still reported (not lost), with no
        # cache-state arg-type noise.
        assert "call-site shape conflict for 'b'" in cold.stdout, cold.stdout
        assert "arg-type" not in cold.stdout, cold.stdout
        for shape in (
            "tuple[Literal[5], Literal[2]]",
            "tuple[Literal[5], Literal[3]]",
            "tuple[Literal[2], Literal[4]]",
            "tuple[Literal[2], Literal[3]]",
            "tuple[Literal[6]]",
        ):
            assert shape in cold.stdout, cold.stdout

        run = subprocess.run(
            [sys.executable, "usemod.py"],
            cwd=work,
            env={**os.environ, "PYTHONPATH": str(ROOT)},
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert run.returncode == 0, run.stderr
        assert run.stdout.strip().splitlines() == [
            "runtime: (5, 2)",
            "runtime: (5, 3)",
            "runtime: (2, 4)",
            "runtime: ValueError",
            "runtime: (6,)",
        ]


LIBMOD146 = '''\
from numty import F32


def dup(x: F32["myhid myrest"]) -> F32["2*myhid myrest"]:
    return x  # type: ignore[return-value]


def inc(x: F32["N M"]) -> F32["N+1 M"]:
    return x  # type: ignore[return-value]
'''

USEMOD146 = '''\
from libmod import dup, inc
from numty import F32


def caller(a: F32["myhid myrest"]):
    y = dup(a)
    reveal_type(y)


def caller2(b: F32["N M"]):
    z = inc(b)
    reveal_type(z)
'''

SAMEFILE146 = '''\
from numty import F32


def f1(x: F32["myhid myrest"]) -> F32["2*myhid myrest"]:
    return x  # type: ignore[return-value]


def f2(x: F32["myhid myrest"]) -> F32["2*myhid myrest"]:
    return x  # type: ignore[return-value]


def use(a: F32["myhid myrest"]):
    y = f1(a)
    z = f2(a)
    reveal_type(y)
    reveal_type(z)
'''


def _run_mypy_files(
    cwd: Path, cache: Path, *files: str
) -> "subprocess.CompletedProcess[str]":
    env = {**os.environ, "PYTHONPATH": str(ROOT), "MYPYPATH": str(ROOT)}
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "mypy",
            "--config-file",
            str(ROOT / "mypy.ini"),
            "--cache-dir",
            str(cache),
            *files,
        ],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_implicit_expr_cold_warm_parity() -> None:
    """Cold/warm/dmypy parity for implicit expr dims (issue #146)."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "libmod.py").write_text(LIBMOD146)
        (work / "usemod.py").write_text(USEMOD146)
        cache = work / "cache"

        cold = _run_mypy_files(work, cache, "usemod.py", "libmod.py")
        with open(work / "usemod.py", "a") as fh:
            fh.write("# edit\n")
        warm = _run_mypy_files(work, cache, "usemod.py", "libmod.py")

        assert cold.stdout == warm.stdout, (
            f"--- cold ---\n{cold.stdout}\n--- warm ---\n{warm.stdout}"
        )
        # Cold used to bail to var-annotated + Any; both must now be
        # precise with no annotation error.
        assert 'Need type annotation for "y"' not in cold.stdout, cold.stdout
        assert 'Need type annotation for "z"' not in cold.stdout, cold.stdout
        assert "tuple[Any, Any]" not in cold.stdout, cold.stdout
        for shape in ("tuple[2*myhid, myrest]", "tuple[N+1, M]"):
            assert shape in cold.stdout, cold.stdout


def test_implicit_two_func_same_file_parity() -> None:
    """Two funcs sharing one implicit spec agree cold and warm (issue #146)."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "both.py").write_text(SAMEFILE146)
        cache = work / "cache"

        cold = _run_mypy_files(work, cache, "both.py")
        with open(work / "both.py", "a") as fh:
            fh.write("# edit\n")
        warm = _run_mypy_files(work, cache, "both.py")

        assert cold.stdout == warm.stdout, (
            f"--- cold ---\n{cold.stdout}\n--- warm ---\n{warm.stdout}"
        )
        assert 'Need type annotation for "y"' not in cold.stdout, cold.stdout
        assert 'Need type annotation for "z"' not in cold.stdout, cold.stdout
        assert "tuple[Any, Any]" not in cold.stdout, cold.stdout
        assert cold.stdout.count("tuple[2*myhid, myrest]") == 2, cold.stdout


LIB324 = '''\
from typing import Literal, TypeVar, overload

from numty import F64

s = TypeVar("s", bound=int)
f = TypeVar("f", bound=int)
C = TypeVar("C", bound=int)
F = TypeVar("F", bound=int)
D = TypeVar("D", bound=int)


@overload
def p(X: F64["s f"], gram: Literal[True]) -> F64["f f"]: ...
@overload
def p(X: F64["s f"], gram: Literal[False]) -> F64["s f"]: ...
def p(X: F64["s f"], gram: bool) -> F64["f f"] | F64["s f"]:
    return X.T @ X if gram else X


@overload
def wi(coef: F64["C F+1"], fit_intercept: Literal[True]) -> tuple[F64[C, F], F64[C]]: ...
@overload
def wi(coef: F64["C F"], fit_intercept: Literal[False]) -> tuple[F64[C, F], float]: ...
def wi(coef: F64["C D"], fit_intercept: bool) -> tuple[F64[C, int], F64[C] | float]:
    if fit_intercept:
        return coef[:, :-1], coef[:, -1]
    return coef, 0.0


def colsum(y: F64["s f"]) -> F64[f]:
    d: F64[f] = y.sum(axis=0)
    return d
'''

USE324 = '''\
import numpy as np

from lib324 import colsum, p, wi
from numty import F64

reveal_type(p(np.zeros((5, 3)), True))
reveal_type(p(np.zeros((5, 3)), False))
reveal_type(colsum(np.zeros((5, 3))))


def use(c1: F64["K G+1"]) -> None:
    reveal_type(wi(c1, True))
'''


def test_string_word_typevar_overload_parity() -> None:
    """Issue 324: overloads spelled with string words of declared
    TypeVars check clean and resolve alike cold and warm (a callee
    served from the cache keeps the variables added to its items)."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "lib324.py").write_text(LIB324)
        (work / "use324.py").write_text(USE324)
        cache = work / "cache"

        cold = _run_mypy_files(work, cache, "use324.py", "lib324.py")
        with open(work / "use324.py", "a") as fh:
            fh.write("# edit\n")
        warm = _run_mypy_files(work, cache, "use324.py", "lib324.py")
        with open(work / "use324.py", "a") as fh:
            fh.write("# edit\n")
        warm_caller_only = _run_mypy_files(work, cache, "use324.py")

        def notes(out: str) -> list[str]:
            return [line for line in out.splitlines() if line.startswith("use324.py")]

        assert cold.stdout == warm.stdout, (
            f"--- cold ---\n{cold.stdout}\n--- warm ---\n{warm.stdout}"
        )
        assert notes(cold.stdout) == notes(warm_caller_only.stdout), (
            f"--- cold ---\n{cold.stdout}\n--- warm ---\n{warm.stdout}"
            f"\n--- warm (caller only) ---\n{warm_caller_only.stdout}"
        )
        assert "error" not in cold.stdout, cold.stdout
        assert "tuple[Literal[3], Literal[3]]" in cold.stdout, cold.stdout
        assert "tuple[Literal[5], Literal[3]]" in cold.stdout, cold.stdout
        assert "ndarray[tuple[Literal[3]]," in cold.stdout, cold.stdout
        assert "tuple[K, G]" in cold.stdout, cold.stdout


LIBMOD582 = '''\
from typing import TypeVar

import numpy as np

from numty import F64

C = TypeVar("C", bound=int)
D = TypeVar("D", bound=int)
M = TypeVar("M", bound=int)
N = TypeVar("N", bound=int)


def flat(w: F64[C, D]) -> F64["C*D"]:
    return w.ravel()


def spectrum(x: F64[N]) -> F64["N//2+1"]:
    return np.abs(np.fft.rfft(x))


def zi_len(b: F64[M], a: F64[N]) -> F64["max(M,N)-1"]:
    return np.zeros(max(len(a), len(b)) - 1)
'''

USEMOD582 = '''\
from typing import TypeVar

import numpy as np

from libmod import flat, spectrum, zi_len
from numty import F64

P = TypeVar("P", bound=int)
Q = TypeVar("Q", bound=int)


def use(x: F64[P], y: F64[Q], w: F64[P, Q]) -> None:
    reveal_type(flat(w))
    reveal_type(spectrum(x))
    reveal_type(zi_len(x, y))
    reveal_type(zi_len(np.zeros(3), np.zeros(7)))
    z: F64["max(Q,P)-1"] = zi_len(y, x)
'''


def test_formula_annotations_cold_warm_parity() -> None:
    """A product, a division and a max read back from the cache (issue 582)."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "libmod.py").write_text(LIBMOD582)
        (work / "usemod.py").write_text(USEMOD582)
        cache = work / "cache"

        cold = _run_mypy(work, cache)
        with open(work / "usemod.py", "a") as fh:
            fh.write("# edit\n")
        warm = _run_mypy(work, cache)

        assert cold.stdout == warm.stdout, (
            f"--- cold ---\n{cold.stdout}\n--- warm ---\n{warm.stdout}"
        )
        assert "error" not in cold.stdout, cold.stdout
        for shape in ("tuple[P*Q]", "tuple[P//2+1]", "tuple[max(P, Q)-1]", "tuple[Literal[6]]"):
            assert shape in cold.stdout, cold.stdout


UNKNOWN_LIB = '''\
from typing import Generic, TypeVar

import numpy as np

from numty import F64

K = TypeVar("K", bound=int)
N = TypeVar("N", bound=int)


class Sel(Generic[N]):
    def __init__(self, x: F64[N]) -> None:
        self.s = x[x > 0]
        self.each = [x[x > i] for i in range(2)][0]


def first(x: F64[6]) -> F64[K]:
    return x[:4]  # type: ignore[return-value]


x: F64[6] = np.arange(6.0)
vals, counts = np.unique(x, return_counts=True)
less = first(x)[1:]
kept = x[x > 1]
both = np.concatenate([x[x > 1][1:], x[x > 2][1:]])
extra = int(x.sum()) - 15
padded = np.concatenate([x, np.zeros(extra)])
'''

UNKNOWN_USE = '''\
from typing import TypeVar

import numpy as np

from lib import Sel, both, counts, kept, less, padded, vals, x
from numty import F64

M = TypeVar("M", bound=int)

p = Sel(x)


def back(y: F64[M]) -> F64[M]:
    return padded + 1.0


for run in (
    lambda: p.s[1:] + p.s,
    lambda: np.diff(vals) + counts,
    lambda: less + less[1:],
    lambda: np.append(both, 1.0) + both,
    lambda: p.each[1:] + p.each,
    lambda: back(x),
    lambda: kept + kept,
):
    try:
        run()
        print("runs")
    except ValueError:
        print("ValueError")
'''


def test_unknown_sizes_read_from_the_cache(tmp_path: Path) -> None:
    """What an unknown size is, and how it prints, comes back with it from the cache or another process.

    Minted where it runs once, it is one size on every use, and not where
    it is minted in a comprehension. A sum with a plain `int` fits a
    declared name at a return. A formula over one prints `?U@line`, not
    the key inside.
    """
    (tmp_path / "lib.py").write_text(UNKNOWN_LIB)
    (tmp_path / "use.py").write_text(UNKNOWN_USE)
    cold = _run_mypy_files(tmp_path, tmp_path / "cache", "use.py")
    with open(tmp_path / "use.py", "a") as fh:
        fh.write("# edit\n")
    warm = _run_mypy_files(tmp_path, tmp_path / "cache", "use.py")
    workers = _run_mypy_files(tmp_path, tmp_path / "workers", "use.py", "-n", "2")
    assert cold.stdout == warm.stdout, f"--- cold ---\n{cold.stdout}\n--- warm ---\n{warm.stdout}"
    assert cold.stdout == workers.stdout, f"--- cold ---\n{cold.stdout}\n--- workers ---\n{workers.stdout}"
    errors = {line.split(":")[1]: line for line in cold.stdout.splitlines() if ": error:" in line}
    assert sorted(errors, key=int) == ["18", "19", "20", "21"], cold.stdout
    assert "?p.?U@13-1 vs ?p.?U@13" in errors["18"] and "[numty-broadcast]" in errors["18"]
    assert "?U@22-1 and ?U@22 are 1 apart" in errors["19"]
    assert "?K@23-1 vs ?K@23-2" in errors["20"]
    assert "?U@25b+?U@25d+1 and ?U@25b+?U@25d are 1 apart" in errors["21"]

    run = subprocess.run(
        [sys.executable, "use.py"], cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(ROOT)},
        capture_output=True, text=True, timeout=120,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.split() == ["ValueError"] * 5 + ["runs"] * 2


FORMULA_LIB = '''\
from typing import Generic, NamedTuple, Protocol, TypeVar

import numpy as np

from numty import F64

N = TypeVar("N", bound=int)


class Base(Generic[N]):
    def grow(self, x: F64[N]) -> F64["N+1"]:
        return np.append(x, 0.0)


class Grow(Protocol):
    def __call__(self, x: F64[N], /) -> F64["N+1"]: ...


class Res(NamedTuple, Generic[N]):
    a: F64["N+1"]
    b: F64[N]


def run(f: Grow, x: F64[N]) -> F64["N+1"]:
    return f(x)
'''

FORMULA_USE = '''\
from typing import Any

import numpy as np

from lib import Base, N, Res, run
from numty import F64


class Child(Base[N]):
    def grow(self, x: F64[N]) -> F64["N+1"]:
        return np.append(x, 1.0)


def grow(x: F64[N]) -> F64["N+1"]:
    return np.append(x, 1.0)


def make(x: F64[N]) -> Res[N]:
    return Res(np.append(x, 1.0), x)


def show(n: int) -> None:
    x = np.zeros(n)
    child: Child[Any] = Child()
    print(child.grow(x).size - n, run(grow, x).size - n, make(x).a.size - n)


for n in (0, 1, 4):
    show(n)
'''

FORMULA_BAD = '''\
import numpy as np

from lib import Base, N, run
from numty import F64


class Bad(Base[N]):
    def grow(self, x: F64[N]) -> F64["2*N"]:
        return np.append(x, x)


def twice(x: F64[N]) -> F64["2*N"]:
    return np.append(x, x)


run(twice, np.zeros(3))
'''


def test_formula_sizes_of_another_module_are_one_size_in_every_run(tmp_path: Path) -> None:
    """`N+1` read from the cache is the `N+1` of the module checked now, and never its `2*N`."""
    (tmp_path / "first.py").write_text("import numpy as np\n\nfrom numty import F64\n")
    (tmp_path / "lib.py").write_text(FORMULA_LIB)
    (tmp_path / "use.py").write_text(FORMULA_USE)
    (tmp_path / "bad.py").write_text(FORMULA_BAD)
    cold = _run_mypy_files(tmp_path, tmp_path / "cache", "use.py", "bad.py")
    with open(tmp_path / "use.py", "a") as fh:
        fh.write("# edit\n")
    with open(tmp_path / "bad.py", "a") as fh:
        fh.write("# edit\n")
    warm = _run_mypy_files(tmp_path, tmp_path / "cache", "use.py", "bad.py")
    # One module in each process: each counts its own type variables from the same number.
    for name in ("first.py", "lib.py"):
        _run_mypy_files(tmp_path, tmp_path / "steps", name)
    steps = _run_mypy_files(tmp_path, tmp_path / "steps", "use.py", "bad.py")
    assert "use.py" not in cold.stdout, cold.stdout
    assert "bad.py:8: error: Return type" in cold.stdout and "[override]" in cold.stdout, cold.stdout
    assert 'bad.py:16: error: Argument 1 to "run"' in cold.stdout and "[arg-type]" in cold.stdout, cold.stdout
    assert cold.stdout == warm.stdout, f"--- cold ---\n{cold.stdout}\n--- warm ---\n{warm.stdout}"
    assert cold.stdout == steps.stdout, f"--- cold ---\n{cold.stdout}\n--- steps ---\n{steps.stdout}"

    ran = subprocess.run(
        [sys.executable, "use.py"], cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(ROOT)},
        capture_output=True, text=True, timeout=120,
    )
    assert ran.returncode == 0, ran.stderr
    assert ran.stdout.split() == ["1"] * 9


POSITIONAL_LIB = '''\
from typing import Callable, Generic, TypeVar, overload

from numty import F64

N = TypeVar("N", bound=int)
D = TypeVar("D", bound=int)


def solve(Z: F64[N, D], delta: F64[N], /) -> F64[D]:
    return Z.T @ delta


class Model(Generic[N]):
    def fit(self, a: F64[N, D], b: F64[D], /) -> F64[N]:
        return a @ b

    @staticmethod
    def apply(p: F64[N, D], q: F64[D], /) -> F64[N]:
        return p @ q


named: Callable[[F64[N, D], F64[N]], F64[D]] = solve
'''

POSITIONAL_USE = '''\
import numpy as np

from lib import Model, named, solve

solve(np.ones((3, 2)), np.ones(4))
Model().fit(np.ones((3, 2)), np.ones(4))
Model.apply(np.ones((3, 2)), np.ones(4))
named(np.ones((3, 2)), np.ones(4))
'''


def test_positional_only_names_cold_warm_parity(tmp_path: Path) -> None:
    """mypy's cache keeps no name of a positional-only parameter: a warm run reads it from the source."""
    (tmp_path / "lib.py").write_text(POSITIONAL_LIB)
    (tmp_path / "use.py").write_text(POSITIONAL_USE)
    cold = _run_mypy_files(tmp_path, tmp_path / "cache", "use.py")
    with open(tmp_path / "use.py", "a") as fh:
        fh.write("# edit\n")
    warm = _run_mypy_files(tmp_path, tmp_path / "cache", "use.py")
    assert cold.stdout == warm.stdout, f"--- cold ---\n{cold.stdout}\n--- warm ---\n{warm.stdout}"
    places = {line.split(":")[1]: line for line in cold.stdout.splitlines() if "[numty-callsite]" in line}
    assert sorted(places) == ["5", "6", "7", "8"], cold.stdout
    assert "(argument 'Z', axis 0) vs 4 (argument 'delta', axis 0)" in places["5"]
    assert "(argument 'a', axis 1) vs 4 (argument 'b', axis 0)" in places["6"]
    assert "(argument 'p', axis 1) vs 4 (argument 'q', axis 0)" in places["7"]
    assert "(argument 1, axis 0) vs 4 (argument 2, axis 0)" in places["8"]


DECORATED_LIB = '''\
from typing import Callable, ParamSpec, TypeVar

from numty import F64

N = TypeVar("N", bound=int)
P = ParamSpec("P")
R = TypeVar("R")


def seeded(f: Callable[[F64[N], F64[N], int], R]) -> Callable[[F64[N], F64[N]], R]:
    def call(a: F64[N], b: F64[N]) -> R:
        return f(a, b, 0)
    return call


def seed_last(f: Callable[[int, F64[N], F64[N]], R]) -> Callable[[F64[N], F64[N], int], R]:
    def call(a: F64[N], b: F64[N], seed: int) -> R:
        return f(seed, a, b)
    return call


def logged(f: Callable[P, R]) -> Callable[P, R]:
    return f


@seeded
def mix(left: F64[N], right: F64[N], seed: int) -> F64[N]:
    return left + right + seed


@seed_last
def shift(seed: int, left: F64[N], right: F64[N], /) -> F64[N]:
    return left + right + seed


@logged
def add(left: F64[N], right: F64[N], /) -> F64[N]:
    return left + right


class Model:
    @logged
    def add(self, left: F64[N], right: F64[N], /) -> F64[N]:
        return left + right
'''

DECORATED_USE = '''\
import numpy as np

from lib import Model, add, mix, shift

mix(np.zeros(3), np.zeros(4))
shift(np.zeros(3), np.zeros(4), 0)
add(np.zeros(3), np.zeros(4))
Model().add(np.zeros(3), np.zeros(4))
'''


def test_names_of_a_decorated_function(tmp_path: Path) -> None:
    """A decorator that takes a parameter away or moves one: a report counts the arguments, and has no name."""
    (tmp_path / "lib.py").write_text(DECORATED_LIB)
    (tmp_path / "use.py").write_text(DECORATED_USE)
    cold = _run_mypy_files(tmp_path, tmp_path / "cache", "use.py")
    with open(tmp_path / "use.py", "a") as fh:
        fh.write("# edit\n")
    warm = _run_mypy_files(tmp_path, tmp_path / "cache", "use.py")
    assert cold.stdout == warm.stdout, f"--- cold ---\n{cold.stdout}\n--- warm ---\n{warm.stdout}"
    places = {line.split(":")[1]: line for line in cold.stdout.splitlines() if "[numty-callsite]" in line}
    assert sorted(places) == ["5", "6", "7", "8"], cold.stdout
    assert all("3 (argument 1, axis 0) vs 4 (argument 2, axis 0)" in places[line] for line in "56"), cold.stdout
    assert all(
        "3 (argument 'left', axis 0) vs 4 (argument 'right', axis 0)" in places[line] for line in "78"
    ), cold.stdout

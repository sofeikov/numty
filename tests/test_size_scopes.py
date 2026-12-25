"""Whose size a name is: a class's, a method's, a local function's, a branch's or a fold's."""
import re

from tests.test_static import FIXTURES, _errors_by_line, _run_fixture, reveals_by_line, run_mypy

_F64 = "numpy.dtype[numpy.float64]"
_BOOL = "numpy.dtype[numpy.bool[bool]]"


def _check_marked(name: str, flags: tuple[str, ...] = ()) -> None:
    """The fixture has an error of the code after `# E:` on each marked line and no other."""
    result = run_mypy(FIXTURES / name, flags=flags)
    lines = (FIXTURES / name).read_text().splitlines()
    marked = {i: found[1] for i, line in enumerate(lines, 1) if (found := re.search(r"# E: ([\w-]+)", line))}
    errors = _errors_by_line(result)
    assert sorted(errors) == sorted(marked), result.stdout
    for line, messages in errors.items():
        assert all(f"[{marked[line]}]" in message for message in messages), messages


def _shapes(name: str, flags: tuple[str, ...] = ()) -> list[str]:
    """The sizes of each revealed array of a clean fixture, in order."""
    result = run_mypy(FIXTURES / name, flags=flags)
    assert result.returncode == 0, result.stdout
    out = [text for _, text in sorted(reveals_by_line(result).items())]
    return [
        text.strip('"').replace("numpy.ndarray[tuple[", "(").replace(f"], {_F64}]", ")").replace(f"], {_BOOL}]", ")")
        for text in out
    ]


def test_unions_of_one_branch_pair_in_an_operator() -> None:
    assert _shapes("union_branch_pairs.py", ("--allow-redefinition",)) == [
        "(N, D) | (?U@22, D)", "(N, D) | (?U@22, D)", "(N) | (?U@22)", "(D, N) | (D, (N+1)//2)",
    ]
    assert _run_fixture("union_branch_pairs.py") == [
        "(5, 2)", "(5, 2)", "(5,)", "(3, 3)", "(3, 3)", "(3,)", "(2, 3)",
    ]


def test_a_mismatch_in_a_pair_of_one_branch_is_reported() -> None:
    _check_marked("bad_union_branch_pairs.py", ("--allow-redefinition",))


def test_a_fold_of_sizes_is_an_int() -> None:
    assert _shapes("folded_sizes_ok.py") == ["(int)"] * 7 + ["(N)", "(N)", "(N) | Literal[0]"]
    assert _run_fixture("folded_sizes_ok.py") == [
        "(12,)", "(12,)", "(16,)", "(16,)", "(16,)", "(9,)", "(8,)", "(4,)", "(4,)", "(4,)",
    ]


def test_an_unknown_size_that_self_holds_is_silent() -> None:
    _check_marked("attribute_selections.py")
    assert _run_fixture("attribute_selections.py") == ["(2,)", "(3,)"]

# Tracing, strict mode and internal errors

## Give-up trace and strict mode

When a hook cannot prove a call it keeps mypy's stub type and says nothing, so a green run does not tell you which shapes were actually checked. Two opt-in knobs make those give-ups visible:

```bash
rm -rf /tmp/numty-cache
NUMTY_TRACE=/tmp/numty.jsonl mypy --cache-dir /tmp/numty-cache repro.py
cat /tmp/numty.jsonl
```

writes one JSON object per hook call that needed attention: `{file, line, col, op, outcome, reason}` with `outcome` one of `solved`, `bail` (a hooked call kept the stubs' type), `unhooked` (a `numpy.*` call with no hook where a known shape flowed in unchecked, e.g. `np.kron`) or `crash` (the hook itself failed; see below). Only modules that are actually re-checked emit events, so use a fresh `--cache-dir` when collecting a trace.

```bash
NUMTY_STRICT=1 mypy repro.py
```

additionally reports every hooked bail as `error: numty could not prove <op>: unsolved (result is unchecked) [numty-unsolved]`. For example, `np.sqrt(8)` bails (its operand is not an array), its `Any` then poisons `... / np.sqrt(8)` whose hook mypy skips, so strict flags the `sqrt` birth site itself. Silence one line with `# type: ignore[numty-unsolved]`.

Strict mode only adds these reports: every inferred type and every other error is the same as without it. mypy matches overloads, splits unions and retries operators by checking a call quietly and dropping the attempt when it raised any error, so the report is recorded where those checks do not see it (an attempt mypy has already dropped, such as an overload whose arguments do not fit, reports nothing). A call checked more than once is reported once.

Not reported, because nothing there has a shape to prove (they still appear in the trace):

- a plain attribute read (`X.dtype`, `np.finfo(X.dtype).eps`, a dataclass field) and the `__next__` of a `for` loop over `range()`;
- a builtin (`len`, `min`, `max`, `divmod`) with no array operand;
- an in-place op (`a += b`, `a /= s`) whose shapes were compared, a reported `[numty-broadcast]` mismatch included.

Unhooked numpy functions (e.g. `np.linalg.eigvals`) are trace-only.

`NUMTY_STRICT` is part of mypy's cache key (the plugin reports it as config data), so switching it on or off re-checks the modules instead of replaying a cached result.

`python -m numty_report` measures the give-ups instead of erroring on them: it runs mypy with tracing on a fresh cache and prints per-file `solved` / `bailed` / `unhooked` / `crashed` counts plus the top bail reasons (the same idea as mypy's `--any-exprs-report`):

```bash
PYTHONPATH=. python -m numty_report --top 5 repro.py
```

```text
repro.py:4: note: Revealed type is "numpy.ndarray[Any, Any]"
Success: no issues found in 1 source file
numty report: 23 traced call(s) in 1 file(s) (694 stub/site-packages event(s) hidden; --all-files to show)
file             solved  bailed  unhooked  crashed  total
repro.py             11       6         6        0     23
top bail reasons (top 5):
  6x typing.SupportsIndex.__index__: unsolved (default stub type kept)
top unhooked ops (top 5):
  6x numpy.linalg._linalg.eigvals
```

mypy's own output passes through and its exit code is kept, so the report can replace a bare `mypy` invocation. Third-party stub and site-packages events are hidden by default (`--all-files` shows them); `--cache-dir` and `--trace-file` override the fresh temporary ones. Bails stay silent by default — erroring on them punishes correct code, which is what strict is for.

## When numty itself fails

A bug inside the plugin never aborts the mypy run, and never passes for a clean result either. The exception is caught, the call keeps the stubs' type, and the line gets

```text
error: numty internal error in numpy.ndarray.__add__: RuntimeError: ... (result is unchecked; please report this)  [numty-internal]
```

The same failure is written to `NUMTY_TRACE` with outcome `crash`. mypy may add a follow-on error of its own on that line (for an operator, `Unsupported operand types`), because any diagnostic raised while it matches overloads ends the match. Turn the report off with `disable_error_code = numty-internal`; the line then goes unchecked silently, as it did before this code existed. A few internal helpers have no source position to report against, and their failures are trace-only.

For a traceback, set `NUMTY_DEBUG=1`: the exception then propagates and mypy stops with `INTERNAL ERROR` (add `--show-traceback`). The test suite runs this way (`tests/conftest.py`), so an exception the plugin would have swallowed fails the tests.

## Wrong-rank arguments: the note under `Never`

An argument of the wrong rank is rejected by mypy itself, with its own `arg-type` error. The parameter's dim TypeVars cannot be solved from a shape of another length, so that error prints them as `Never`; numty adds a note under it with the dims as declared. For `rank.py`:

```python
from typing import TypeVar

from numty import F32

N = TypeVar("N", bound=int)
A = TypeVar("A", bound=int)


def act(action: F32[A]) -> None: ...


def run(batch: F32[N, A]) -> None:
    act(batch)  # forgot the [i]
```

```text
rank.py:13: error: Argument 1 to "act" has incompatible type "ndarray[tuple[N, A], dtype[floating[_32Bit]]]"; expected "ndarray[tuple[Never], dtype[floating[_32Bit]]]"  [arg-type]
rank.py:13: note: "act" declares parameter "action" with shape (A,); the argument has shape (N, A) (rank 2, not 1)
```

mypy's error line still says `Never`; the names are in the note only. An argument dim numty knows only as a plain `int` (say a size `n: int`) prints as `int` in the note. The note infers an inline argument such as `act(np.zeros((n, 3)))` on its own, so its shape can be more precise than the one in mypy's error line above it.

The note carries the same `arg-type` code, so `# type: ignore[arg-type]` or `disable_error_code = arg-type` silences both. It is added only to explicit calls with plain arguments: not to `*args`/`**kwargs` actuals, and not to operators, indexing or `in`, which mypy reports under `operator`, `index` or `assignment` instead.

## The edit that gives the declared shape: the note under a shape report

When a broadcast, a matrix product, a concatenate or a stack is reported and its result goes where a shape is declared (a return, an annotated local), numty asks shaperules' [`repairs`](https://sofeikov.github.io/shaperules/) for a small edit of the operands that gives that shape: an axis of size 1 added, two axes swapped, an axis moved, an axis of size 1 dropped, or the two factors of a product exchanged. The edit holds for every size of the names. For `scale.py`:

```python
from typing import TypeVar

from numty import F64

N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)


def scale(x: F64[N, K], s: F64[N]) -> F64[N, K]:
    return x * s
```

```text
scale.py:10: error: broadcast at trailing axis 0 (shapes (N, K) vs (N,)): K and N are different names  [numty-names]
scale.py:10: note: s[..., None] in place of s gives (N, K), the declared shape
```

The size tests around the call count: under `assert s.shape[0] == x.shape[0]` the note is also given when `s` is `F64[M]`.

The note is added only when each operand is written as a name or an attribute (`s`, `self.w`), so the edit can be shown as code, and only when one of the edits gives the declared shape. It carries the report's code, so `# type: ignore[numty-names]` silences both.

## The view that gives the declared shape: the note under a mypy error

When mypy reports that a returned value, a value assigned to an annotated name or an argument has another array shape than the declared one, numty looks for the shortest chain of `reshape`, `swapaxes`, `transpose` and similar calls between the two shapes ([`synthesize_adapter`](https://sofeikov.github.io/shaperules/) of shaperules). For `heads.py`:

```python
from typing import TypeVar

from numty import F64

B = TypeVar("B", bound=int)
T = TypeVar("T", bound=int)
H = TypeVar("H", bound=int)
D = TypeVar("D", bound=int)


def split_heads(x: F64["B T H*D"], h: H) -> F64[B, H, T, D]:
    return x


def predict(x: F64[B, T], w: F64[T, D]) -> F64[D, B]:
    y = x @ w
    return y
```

```text
heads.py:12: error: Incompatible return value type (got "ndarray[tuple[B, T, D*H], dtype[float64]]", expected "ndarray[tuple[B, H, T, D], dtype[float64]]")  [return-value]
heads.py:12: note: x.reshape((x.shape[0], x.shape[1], h, -1)).swapaxes(1, 2) gives (B, H, T, D), the declared shape
heads.py:17: error: Incompatible return value type (got "ndarray[tuple[B, D], dtype[float64]]", expected "ndarray[tuple[D, B], dtype[float64]]")  [return-value]
heads.py:17: note: y.swapaxes(0, 1) gives (D, B), the declared shape
```

The sizes in a `reshape` come from the parameters of the function, with one `-1` at most. When the parameters do not give enough of them, the sizes are written by name (`x.reshape((B, T, H, D))`) and you fill them in. The code uses the words of the library: `permute` and `transpose(0, 1)` for PyTorch.

The shapes prove which size each axis has, not what you meant by it. So there is no note when:

- the shapes do not say which axis goes where, as from `(N, N, M)` to `(N, M, N)`;
- only a `reshape` that mixes two axes gives the shape, as from `(3, 4)` to `(2, 6)`;
- a product such as `H*D` would have to be split and the array is not a parameter, or arithmetic on parameters. `x.reshape(b, h * t, d)` has an axis of H rows of T, and its type `(B, H*T, D)` equals `(B, T*H, D)`;
- a size is `Any`, a plain `int` or a `*Batch` pack;
- the numbers in one shape are a product of more than 24 primes, or one of them is above 2**32, where the search would take too long. `(4096, 4096)` has 24 primes. When both shapes have the same numbers, those do not count.

A product in the annotation of a parameter is split in the order in which it is written: `H*D` is H rows of D. A literal size is split in the order in which the declared shape lists the factors, and neighbours are merged in the order in which they stand. Check this when your data is laid out the other way. On a line with letters outside ASCII the expression is shown as `(...)`, because the columns of mypy's parser are not exact there.

The note carries the code of the error, so `# type: ignore[return-value]` silences both. To change the source of a whole function, use [`numty_codmod --repairs`](../guide/repairs.md).

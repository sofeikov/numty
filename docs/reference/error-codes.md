# Error codes

Every numty diagnostic carries one of eleven mypy error codes, so each kind can be silenced or selected on its own:

| Code | Covers | Example message |
|---|---|---|
| `numty-shape` | dims, ranks or size arguments that do not fit the operation (matmul, reshape, concatenate, linalg, einsum, …) | `matmul inner dimensions disagree: 3 vs 2` |
| `numty-broadcast` | elementwise operands (arithmetic, comparisons, ufuncs, `where`, `broadcast_*`, index arrays) that do not broadcast | `broadcast shapes disagree at trailing axis 0: 3 vs 4` |
| `numty-callsite` | one shape variable bound to two sizes by the arguments of a call: two literals, two symbolic sizes that no values make equal (`R` and `R-1`), or a formula parameter (`F64["R+1"]`) against the size another parameter gives `R` | `call-site shape conflict for 'batch': 4 (argument 'x', axis 0) vs 5 (argument 'y', axis 0)` |
| `numty-axis` | axis or index arguments out of range, duplicated or mismatched; zero slice steps; non-integer index arrays; einsum output labels | `axis 2 is out of range for 2 dimensions (shape (4, 3))` |
| `numty-bail` | correct code numty cannot check and says so loudly (stacks of dynamically built sequences whose items have no known shape) | `stack: the items have no known shape; annotate the items or ignore` |
| `numty-annotation` | malformed `F64[...]`-style annotations | `F64 needs its dims, e.g. F64[N, M], or F64[()] for a 0-d array` |
| `numty-names` | on by default (turn off with `disable_error_code = numty-names`): two different named sizes where one size is needed, inside a function generic in both (broadcast, mask, assignment, call) | `broadcast at trailing axis 0 (shapes (B,) vs (A,)): B and A are different names` |
| `numty-cast` | opt-in (`enable_error_code = numty-cast`): an indexed assignment whose value has a kind the target cannot hold without loss (floats into an integer array) | `assignment casts float32 into int64 (values are truncated); use .astype(...) if this is meant` |
| `numty-value` | a Python number written as a constant that NumPy, torch or JAX refuses for its value beside an array of its type: an int that does not fit, an integer to a negative power, an exponent torch refuses | `` `+` raises OverflowError: the Python int 1000 does not fit the type NumPy casts it to `` |
| `numty-unsolved` | opt-in `NUMTY_STRICT=1` report: a hooked call numty could not prove, so the result is unchecked | `numty could not prove __call__: unsolved (result is unchecked)` |
| `numty-internal` | numty itself failed on this expression (a plugin bug), so the result is unchecked | `numty internal error in numpy.ndarray.__add__: RuntimeError: ... (result is unchecked; please report this)` |

For example, `codes.py`:

```python
import numpy as np
from numty import F64, batch


def pair(x: F64[batch], y: F64[batch]) -> None: ...


def demo(blocks: list[np.ndarray], bad: F64) -> None:
    a, b = np.zeros((4, 3)), np.zeros((2, 5))
    np.matmul(a, b)                     # numty-shape
    pair(np.zeros(4), np.zeros(5))      # numty-callsite
    np.where(a > 0, a, np.zeros(4))     # numty-broadcast
    a.sum(axis=2)                       # numty-axis
    np.stack([b for b in blocks])       # numty-bail
```

```text
codes.py:8: error: F64 needs its dims, e.g. F64[N, M], or F64[()] for a 0-d array  [numty-annotation]
codes.py:10: error: matmul inner dimensions disagree: 3 vs 2  [numty-shape]
codes.py:11: error: call-site shape conflict for 'batch': 4 (argument 'x', axis 0) vs 5 (argument 'y', axis 0)  [numty-callsite]
codes.py:12: error: where shapes disagree: broadcast shapes disagree at trailing axis 0: 3 vs 4 (shapes (4, 3) vs (4,))  [numty-broadcast]
codes.py:13: error: axis 2 is out of range for 2 dimensions (shape (4, 3))  [numty-axis]
codes.py:14: error: stack: the items have no known shape; annotate the items or ignore  [numty-bail]
```

Code that stacks or concatenates lists built at runtime can turn the bails off and keep every real shape error:

```ini
[mypy]
plugins = numty_plugin
disable_error_code = numty-bail
```

or per line, `np.stack([b for b in blocks])  # type: ignore[numty-bail]`, which still reports a shape error on that line. All but `numty-names` and `numty-cast` are sub-codes of `misc`, so an existing `# type: ignore[misc]` or `disable_error_code = misc` keeps covering them (and does not cover `numty-names`). Under `--warn-unused-ignores` (part of `--strict`), mypy then asks for the narrower code (`Unused "type: ignore" comment, use narrower [numty-shape] instead of [misc] code`), so switch those comments to the `numty-*` code when upgrading.

## A call that matches no overload

When a call to an overloaded function or method with an array in its items matches no item, mypy reports the argument against the first item that fits by erased types and gives the call that item's return type, so an operator or a `return` around the call would fail on it as well. numty makes the call's type `Any` instead: mypy's error is the only one, and a note names the item whose parameter has the argument's rank when that item declares another shape (issue 416, `tests/fixtures/bad_overload_no_match.py`):

```python
class Cov(Generic[D]):
    @overload
    def colorize(self, x: F64[D]) -> F64[D]: ...
    @overload
    def colorize(self, x: F64[P, D]) -> F64[P, D]: ...


def rvs(mean: F64[D], cov: Cov[D], x: F64[D, P]) -> F64[P, D]:
    return mean + cov.colorize(x)
```

```text
error: Argument 1 to "colorize" of "Cov" has incompatible type "ndarray[tuple[D, P], dtype[float64]]"; expected "ndarray[tuple[D], dtype[float64]]"  [arg-type]
note: the overload of "colorize" of "Cov" that takes rank 2 declares parameter "x" with shape (P, D); the argument has shape (D, P)
```

The note shares the error's code. A call that matches an item keeps that item's return type, and numpy's own overloads are left as they are.

## Different names: the `numty-names` code

!!! note "Behaviour change: on by default"
    `numty-names` used to be opt-in (`enable_error_code = numty-names`) and is now on by default (issue #327). On about 3,600 lines of annotated scikit-learn code it caught 41 more of 149 seeded shape bugs (66 to 107), for 3 false positives on the correct code. Code that checked clean before may now get `[numty-names]` errors; to keep the old behaviour, [turn the code off](#turning-it-off). An existing `enable_error_code = numty-names` is harmless.

`F64[N] + F64[M]` runs when `N == M`, so it is not provably wrong. A function generic in `N` and `M` has to work when they differ, though, and most plausible mistakes in such a body pair two different names: a mask on the wrong axis, a transposed matrix, a per-row array against a per-group one. numty reports them (issue #280), including selection counts (issue #288) and the sizes a function or an object chose (`?K@12`, `?ctx.E`, see [A size the function chooses](../guide/unknown-dims.md#a-size-the-function-chooses)), and one unknown against itself plus a constant (`?U@12 and ?U@12-1 are 1 apart`). One selection count or one size a function chose against itself plus a constant (`?K@12-1` against `?K@12-2`) is wrong for every size, like `N-1` against `N-2`, and is a default `[numty-broadcast]` error; only where it is minted in a loop or a comprehension, and so stands for a size per run, is it left to this code (issue 328).


```python
def f(d: F64[A, B], mask: Bool[B], v: F64[B], w: F64[A]) -> None:
    d[:, mask]       # fine
    d[mask]          # a mask of length B on an axis of size A
    d.T - v          # (B, A) - (B,)
    d[0] = w         # A into B
    np.concatenate([d, d.T], axis=1)
```

```text
error: boolean index on axis 0 (shape (A, B)): B and A are different names  [numty-names]
error: broadcast at trailing axis 0 (shapes (B, A) vs (B,)): A and B are different names  [numty-names]
error: assignment of shape (A,) into target of shape (B,): A and B are different names  [numty-names]
error: concatenate dimension 0 (shapes (A, B) vs (B, A)): A and B are different names  [numty-names]
```

When a side is a formula the report ends in `different sizes`: `N and N*N are different sizes`.

It covers a broadcast (operators, comparisons, ufuncs, `where`), a boolean mask, an indexed assignment, `concatenate` and `stack`, a contraction (`@`, `matmul`, `dot` and `ndarray.dot`, `inner`, `tensordot`, an `einsum` label), where two different names on the contracted axes are the forgotten `.T`, and a call that binds one name of the callee to two names of the caller (`score(ids: I64[K], d: F64[P, K])` given an `I64[B]` and an `F64[B, A]`). Only a name the call binds counts: in a `Callable[[F64[N], F64[N]], ...]` parameter `N` is the caller's, so an argument of another size is mypy's `[arg-type]` alone (issue 363). A report inside an operand is the operator's only error: `v - np.dot(A, x)` gets no `Unsupported operand types` follow-on; another error in an operand (a wrong call in it) keeps mypy's own check of the operator (`tests/fixtures/bad_names_messages.py`):

```python
def f(a: F64[N, H], w: F64[K, H]) -> None:
    a @ w            # should be a @ w.T
```

```text
error: matmul inner dimensions (shapes (N, H) vs (K, H)): H and K are different names  [numty-names]
```

A report on `hstack`, `vstack`, `stack`, `column_stack` or `dstack` of a list of arrays is the call's only error too: mypy adds no `list[object]` `[arg-type]` error for the list (issue 409).

With the code off a contraction over two names is silent and keeps the outer dims, `(N, H)` here, which are the result's whenever the call runs (`tests/fixtures/bad_matmul_names_optin.py`). It does not cover shapes with `*Ts`, nor a contraction with an operand that is a union of arrays (mypy checks its members with errors held back). A literal, an `int` and an `Any` against a name stay silent, and so do two names of a callee that a call binds to one size. An unknown (`?U`) stays silent too, also when an attribute holds it (`self.x = x[self.keep]` and `self.y = y[self.keep]` meet with no report), with one exception: the count of a boolean mask is a size of its own under this code, so it is reported against a named size and against another mask's count (see [Unknown dims](../guide/unknown-dims.md)). The code also covers index positions: positions on one named size used on an axis of another, and positions that may run past the axis. Where two names are known to be one size, give them one name. The fixture is `tests/fixtures/names_opt_in.py`.

### A size a test has settled

A size test in the code around a call holds for the call. numty reads the test and gives it to the shape rule as a fact (issues 404, 596):

```python
def project(x: F64[K, N], w: F64[M, D]) -> F64[K, D]:
    if x.shape[1] != w.shape[0]:
        x @ w                    # error: matmul inner dimensions disagree: N vs M given the size test above
        raise ValueError
    return x @ w                 # N is M here: no [numty-names] report


def heads(x: F64[N, D], h: H, k: K) -> F64[N, H, K]:
    assert x.shape[1] == h * k
    return x.reshape(x.shape[0], h, -1)      # D is H*K, so -1 is K


def one_state(C: F64[P, N], B: F64[N, M], x: F64[K]) -> F64[P, M, K]:
    if C.shape[1] == 1:
        # N is 1 here: (P, 1, K) * (1, M, 1) is (P, M, K)
        return C[:, :, np.newaxis] / x * B[:, :, np.newaxis]
    raise NotImplementedError
```

**What is read.** The comparisons `==`, `!=`, `<`, `<=`, `>`, `>=` and chains of them (`0 < n < 4`), `n % 4 == 0` and `not n % 4` with an integer divisor, a bare `if n:`, and two whole shapes (`x.shape == y.shape`, `x.shape == (n, 3)`). A side is an integer, a value mypy types as a named size, or `+`, `-` and `*` of such sides. Values are `X.shape[i]` of `X: F64[..., N, ...]`, `len(X)` (its first axis), a parameter `n: N`, a local or an attribute that holds `X.shape[i]`, a local each of whose bindings is a plain `n = <value>` of the same size (`n = len(z)` in one branch of an `if` and `n = z.shape[0]` in the other, issue 580), and a property whose body is `return self.X.shape[i]`, where the size is one of the class's own names (`class Model(Generic[N])`). The size of a slice stops at 0: after `rest = x[2:]`, `rest.shape[0] == 0` says that N is at most 2, and `rest.shape[0] == 3` says that it is 5. A parameter `n: int` is not a named size, so a test on it says nothing. `and`, `or` and `not` are taken apart where the result is still certain.

**Where it counts.** In the branch of an `if` (or `elif`) that holds, after an `assert`, and after an `if` whose branch ends in `raise`, `return`, `continue` or `break`, for the rest of that block. In the other branch the opposite counts. A test in an expression counts for what runs after it: in the arms of a conditional expression (`x @ x if n == d else None`), and in the operands after it in an `and` or an `or` (`len(a) == len(b) and (a + b).any()`). When one branch ends that way, the tests of the branch that goes on count too: after `if len(x) < len(y): raise ...` with `elif len(x) > len(y): raise ...`, both tests are false. A test does not count after its `if` block ends, in a nested function, lambda or generator expression, for a `global` or `nonlocal` name, or when the tested name (or a prefix of the tested expression, as `self.nstates`) is assigned between the test and the use, or anywhere in a loop that holds the use and not the test.

**What it changes.** The broadcasts, the products, `reshape`, `squeeze`, `broadcast_to`, `concatenate`, `stack` and the other joins are decided with it. Two names a test makes equal are one size for every `numty-names` check. A `max` or `min` of sizes is the one a test says it is: after `if n < m: raise ...`, `min(M, N)` is `M`. A size in a returned value (an item of a returned tuple, list or dict and a local that is returned too) or in the value of an annotated assignment stands for the declared size it is equal to. A local that mypy checks in another place (`xs.append(m)`) keeps the names it was made with. `if n != m: x + y` stays a `numty-names` report and not a proven error, because one of the two can still be 1. The fixtures are `tests/fixtures/size_facts_ok.py`, `tests/fixtures/bad_size_facts.py`, `tests/fixtures/size_facts_slices.py`, `tests/fixtures/size_facts_extremes.py`, `tests/fixtures/size_facts_expressions.py`, `tests/fixtures/size_at_one_ok.py` and `tests/fixtures/bad_size_at_one.py`.

### Turning it off

```ini
[mypy]
plugins = numty_plugin
disable_error_code = numty-names
```

or `--disable-error-code numty-names` on the command line, a per-module section (`[mypy-mypackage.legacy]` with `disable_error_code = numty-names`), a `# mypy: disable-error-code="numty-names"` comment at the top of one file, or `# type: ignore[numty-names]` on one line. mypy's usual rules apply: an enable beats a disable at the same level, and a per-module setting beats the global one.

With the code off, two different names meet silently, as before issue #327: nothing is reported (not even mypy's own `[operator]` error), and an axis where they meet is a fresh unknown, so `x - y` with `x: F64[N, 3]` and `y: F64[M, 3]` is `(?U, 3)`. A wrong shape then shows up later if at all: at a `return` or an annotated local that declares a name (`?U@12 vs N`), or at a provable clash further on. A contraction keeps its outer dims, selection counts and the sizes a function chose are plain unknowns, and positions that may run past an axis are silent.

## Lossy indexed assignment: the opt-in `numty-cast` code

numpy's indexed assignment (`a[:] = v`, a mask or fancy index, a single position) casts with `casting="unsafe"`, so floats written into an integer array are truncated with no error at run time: `rows[:] = [0.5, 1.7, 2.2, 3.9]` leaves `[0, 1, 2, 3]`. Every shape is right, so the default checks say nothing. Turn the check on to have the dtype of the write compared too (issue 308):

```ini
[mypy]
plugins = numty_plugin
enable_error_code = numty-cast
```

```python
def f(rows: I64[N], times: F32[N], keep: Bool[N]) -> None:
    rows[:] = times                        # floats into an integer array
    rows[keep] = times[keep]
    rows[0] = 1.5
    rows[:] = times.astype(np.int64)       # fine: the cast is meant
```

```text
error: assignment casts float32 into int64 (values are truncated); use .astype(...) if this is meant  [numty-cast]
error: assignment casts float32 into int64 (values are truncated); use .astype(...) if this is meant  [numty-cast]
error: assignment casts float into int64 (values are truncated); use .astype(...) if this is meant  [numty-cast]
```

A write is reported when numpy's `np.can_cast(value, target, casting="same_kind")` is false, that is when the value's kind comes later than the target's in bool, unsigned, signed, float, complex:

- float or complex into an integer or bool array (values are truncated, or become `True`/`False`);
- complex into float (the imaginary part is dropped);
- integer into bool, and signed into unsigned (negative values wrap around).

Integer into float, unsigned into signed, bool into anything and a change of width within one kind (`float64` into `float32`, `int64` into `int32`) stay silent, as does a value whose dtype is unknown or `Any`. Python scalars count by their kind: a `float` into an integer array is reported, an `int` into a float or integer array is not, and an `int` into a bool array is reported unless it is the literal `0` or `1`. A list of Python scalars (`[0.5, 1.7]`) counts by its element. An intended truncation (`counts[:] = np.floor(x)`) says so with `.astype(...)` on the value. The in-place operators (`rows += times`) are refused by the numpy stubs already and are not reported again; `rows[0] += 1.5` is an assignment of `rows[0] + 1.5` and is reported. The fixtures are `tests/fixtures/bad_setitem_cast.py` and `tests/fixtures/setitem_cast_ok.py`.

## A Python number refused for its value: the `numty-value` code

NumPy casts a Python int to the type of the array beside it and raises when the int does not fit: `int8_array + 1000` is an `OverflowError`, as are `uint8_array & -1` and `int8_array << 200`. An integer array to a negative power is a `ValueError`. torch and JAX take more and refuse other values: torch wraps an int that fits int64 into an `int8` tensor and refuses one from 2\*\*64, and it refuses some exponents by their value (`int8_tensor ** 128`, `float16_tensor ** 1e300`); JAX wraps an int that fits its default integer, int32 or int64 by `JAX_ENABLE_X64`, and refuses one past it. Every shape is right, so the other checks say nothing; numty asks shaperules for the call with the number's value and reports the refusal:

```python
from typing import Final

BIG: Final = 2**40


def f(a: I8[N], i: I64[N]) -> None:
    a + 1000
    1000 + a
    a + BIG
    i ** -1
    np.add(a, 1000)
    a + 100            # fine
    a < 1000           # fine: a comparison takes any Python int
```

```text
error: `+` raises OverflowError: the Python int 1000 does not fit the type NumPy casts it to  [numty-value]
error: `+` raises OverflowError: the Python int 1000 does not fit the type NumPy casts it to  [numty-value]
error: `+` raises OverflowError: the Python int 1099511627776 does not fit the type NumPy casts it to  [numty-value]
error: `**` raises ValueError: integers to negative integer powers are not allowed  [numty-value]
error: add raises OverflowError: the Python int 1000 does not fit the type NumPy casts it to  [numty-value]
```

The value is read where mypy's constant folding reads one: a literal, a negative literal, a sum, product, power or shift of literals (`2**64`, `1 << 40`), and a `Final` name bound to one. A number mypy types without a value (`n: int`, or a name that is not `Final`) is not read, and nothing is reported for it. The check covers the arithmetic, bitwise and comparison operators of an array, their reflected and in-place forms, and a call of a two-input ufunc (`np.add`, `np.power`, `torch.pow`, `jnp.add`). The array's element type has to be known. A NumPy scalar on the left (`np.int8(1) + 1000`) is not checked. The fixtures are `tests/fixtures/bad_value_operands.py`, `tests/torch_fixtures/values.py` and `tests/jax_fixtures/values.py`.

The same answer by value gives the element type of `bool_array ** 2`: NumPy sends the operator with the exponent 2 to `square`, which answers int8, where `np.power(b, 2)` and any other exponent give int64. torch gives int64 for both, and JAX its default integer.


# Limitations, stated plainly

numty prefers silence to a wrong claim. This page lists where it goes
quiet, where it is approximate, and what to write instead.

## JAX

The full list is in the [JAX guide](../guide/jax.md#what-stays-unknown).
In short:

- Only `jax.jit` is seen through. The result of `jax.grad(f)(x)` or
  `jax.vmap(f)(x)` is `Any`.
- `jax.lax`, `jax.scipy`, and most of `jax.random` and `jax.nn` return
  `numty.jax.Array[Any, Any]`: no shape, no report.
- The mode (32-bit or 64-bit types) is read from the `JAX_ENABLE_X64`
  environment variable of the mypy run, not from a
  `jax.config.update` call in the code.
- The annotation `jax.Array` is read as `numty.jax.Array[Any, Any]` in
  a file that imports JAX, so that code annotated either way can call
  the other. A reveal or an error message names that type.
- A call of a function under `jax.jit` is checked against the
  signature as written, so an argument the annotation refuses is an
  `[arg-type]` error that mypy alone does not report (it types the
  call as `Any`).
- numty's answers were held against JAX 0.12.1. An older or newer JAX
  whose stubs name a function differently leaves that function
  unsolved, not wrong.

## Other type checkers

- The plugin is mypy-only and pinned to mypy internals that occasionally
    shift. `ty` and pyright users get layers 1–2, which still catch rank and
    fixed-size bugs. They do not get the `F64`-style heads: ty 0.0.97
    rejects correct calls into head-annotated functions too (a `(2, 3)`
    array passed to `F64[batch, features]` is an `invalid-argument-type`
    error; [#5](https://github.com/sofeikov/numty/issues/5)).
- **Adopting numty in a repo that gates on ty (or pyright) alone:** the
    heads give that gate no shape checking at all. Every call that passes
    an `ndarray` into an `F64[...]` signature is an error there, correct or
    not, so the heads
    cost the full annotation effort and catch nothing. Shapes that must
    hold under such a gate go in layers 1–2 or `FlexArray`, which are
    plain `ndarray` types to every checker:

    ```python
    # fixed rank: either spelling works under mypy+plugin, ty and pyright
    def f(x: FlexArray[tuple[N, T, C], np.dtype[np.float16]]) -> ...: ...
    def f(x: np.ndarray[tuple[N, T, C], np.dtype[np.float16]]) -> ...: ...
    ```

    ty checks rank, `Literal` sizes and dtype through these, and the
    rank-generic [`squared_norm`](../examples/rank-generic.md) also works there: ty 0.0.97 reveals
    `(5, 7)` for a `(5, 7, 2)` input and rejects `(5, 7, 3)` with
    `invalid-argument-type` (the two `type: ignore[type-var]` notes are
    for mypy; ty does not need them). pyright 1.1.408 flags the same two
    bugs in [tests/fixtures/flex_portable.py](https://github.com/sofeikov/numty/tree/main/tests/fixtures/flex_portable.py),
    which the suite checks under mypy+plugin and ty. Neither does any
    solving: `matmul` inner dims, broadcasts and call-site `TypeVar`
    conflicts pass silently and stay mypy+plugin only. Making the heads
    themselves rank-check without the plugin is still open in
    [#5](https://github.com/sofeikov/numty/issues/5).
- Without the plugin, `matmul` returns a loose type: usable but unchecked.

## mypy behaviour

- On lines the solver rejects, mypy may add its own follow-on error next
    to ours (an overload complaint for tuple `reshape`, `Unsupported
    operand` for broadcast ops, a `DTypeT` type-var complaint for `fft`
    with a bad `n`). Ours is the readable one. An index error no longer
    gets mypy's `Invalid index type` on top (issue 333): it is reported
    past the overload trial that mypy runs for a key that is not all
    arrays, so the trial does not fail. The same holds for an operator
    whose operand reports (`v - np.dot(A, x)` with a names report inside
    the `dot`): mypy no longer adds `Unsupported operand types` (issue
    363).
- Test runs use a dedicated mypy cache dir cleared per suite run (see
    `test_static.py`): mypy does not reliably invalidate plugin results
    across plugin edits, so never trust the default cache while hacking
    on the plugin.
- The `@` operator solves through the same matmul hooks as raw
    `np.matmul` and the `numty.matmul` wrapper (`__matmul__`/`__rmatmul__`,
    with `__imatmul__` checked in place): wrong shapes fail with the same
    `[numty-shape]` error and correct shapes stay precise instead of
    dissolving to `Any`.
- numty needs mypy to follow imports (the default). Under
    `--follow-imports=skip` mypy skips `numty` itself, so every
    `F64[...]`-annotated parameter and return becomes `Any` and nothing
    through them is checked, with no warning. The ufunc generic aliases
    also stay unresolved, so bare `np.sqrt`-style calls bail out;
    operators, methods, and real `def` stubs on plain numpy arrays are
    unaffected. If you need `skip`, keep following `numty` with a
    per-module override, which brings the heads back (ufunc calls still
    bail):

    ```ini
    [mypy-numty]
    follow_imports = normal
    ```
- Unannotated functions are not checked: mypy skips their bodies unless
    `check_untyped_defs` is on (see [Get started](../get-started.md#recommended-mypy-settings)).
- An inline call to an overloaded function nested directly inside an
    overloaded numpy call dissolves to `Any` (mypy keeps the
    overload-inferred type over the hook result): hoist it to a local
    first (`kernel = gaussian_kernel(...); np.where(cond, kernel, 0.0)`).
- A formula as a type argument of a base class (`class AR(Model[N,
    "N-1"])`) is also read by mypy as a runtime expression, where a string
    that is not a type is `Invalid type comment or annotation
    [valid-type]`. mypy analyzes each argument of that expression on its
    own, so the hook that reads `Model[...]` does not see the string,
    and no hook runs for a lone string. numty still gives the base its
    formula; silence that line with `# type: ignore[valid-type]`. In an
    annotation the formula needs nothing (issue 358).
- A name of a user-class return that no parameter binds (`def ar(y:
    F64[N]) -> Model[N, W]`) does not take a size with a parameter's name
    in it: `return Model(y, y[1:])` is `got "Model[N, N-1]", expected
    "Model[N, W]" [return-value]`, as `return y[1:]` under `-> F64[W]`
    is. Such a name takes a size born in the body (`y[y > 0]`); a size
    the parameters fix is written as the formula, `-> Model[N, "N-1"]`
    (issue 358).
- An overload implementation whose parameter is a union with two
    members of one rank, one of them naming a size the others do not
    (`x: F64[K] | F64["K-1"] | F64[K, N]`, or `F64[K] | F64[M]`), gets
    mypy's `Overloaded function implementation does not accept all
    possible parameters [misc]`. mypy solves that size from the union
    alone, which gives it nothing, and no plugin hook runs in that check.
    Calls of the overloads are checked as usual; silence the
    implementation line with `# type: ignore[misc]` (issue 415).
- A `Protocol` member that returns a formula over the protocol's names
    matches a class that returns the same formula over its own only at a
    call. There the signature hook compares the members itself, with the
    class's formulas written over the protocol's names, and accepts
    `via(m, x)` (`m: Merwe[Literal[4]]`, `p: Pts[X]`). An annotated local
    (`p: Pts[Literal[4]] = m`) and a `return m` under `-> Pts[N]` stay
    mypy's `[assignment]` and `[return-value]` errors: mypy compares the
    two methods in its own subtype check, without putting the type
    arguments into a formula (`2*X+1` against `2*N+1`), and no plugin hook
    runs there. The hook that reads the annotation `Pts[Literal[4]]` does
    not see the value assigned. Declare the protocol's formula position
    with `int` there (issue 358).
- A user generic class is invariant in its size parameters, as mypy
    declares it: `Sys[N]` where `Sys[int]` is declared is accepted at a
    call (issue 279) but not at a `return` or an annotated local, which
    stay mypy's `[return-value]` and `[assignment]` errors (issue 358).
    Both run in mypy's own subtype check, where no plugin hook runs. The
    hook that reads the annotation could only write `Sys[int]` as
    `Sys[Any]` at every use, parameters and returns included, which
    changes what every caller gets from it, so numty does not. Nor does
    numty make the parameters covariant: mypy would then refuse every
    method that takes the bare name (`def resize(self, n: N)`).
    Where the class never takes the name in a method, declare the
    variable `covariant=True` yourself.

## Symbolic sizes

- A shape error on symbolic dims is about sizes in general, not about
    every size. `signal[:, 1:] - signal` is reported as `time-1` vs
    `time`, and that is wrong code for any `time` above 2, but numpy
    accepts it when `time` is 0 (both sides empty), 1 (the empty side
    broadcasts) or 2 (a length-1 axis broadcasts). The same holds for
    `N+1` against `N`. The oracle counts an error as false only when
    numpy accepts the expression at every set of sizes it tries.
- The same holds for a size with no name that is still one size: the
    count of one mask variable and a size a function chose for a name
    of its return (`?K@12`). `np.diff(tps, n=1)` against
    `np.diff(tps, n=2)` is reported as `?K@12-1` vs `?K@12-2`. Minted
    in a loop or a comprehension (a call there, a mask variable bound
    there, a variable holding an object bound there) such a size is a
    size per run and nothing is proved from it; the same goes for any
    other unknown (`?U@14` from an inline mask) minted there: one site can
    stand for the items of a comprehension. One minted elsewhere ran once
    and is one size against itself in a contraction or a broadcast
    (`q @ r` of one `np.linalg.qr`, issue 352). A value kept across calls of a
    function (an attribute holding last call's selection) is not
    seen as another size.
- An in-place op that grows a `1` axis to a size over names is
    reported: `G *= K[..., np.newaxis]` with `G` of shape `(N, 1, M)`
    and `K` of `(N, N)` fits only when `N` is 1, as the literal `(4, 4,
    1)` into `(4, 1, 3)` does not.
- A name against an `int`, `Any` or unknown size in a broadcast is
    kept as the name (issue 333): the other side is the name or 1 when
    the broadcast is valid. A name that is 1 at run time broadcasts to
    the other size instead, which this misses, as `np.cov` below does.
- `np.cov` squeezes its result, so a single variable gives `()`. numty
    knows that for a literal 1 (`np.cov` of `(1, N)`) and a vector,
    not for a named size that is 1 at run time: `(D, N)` is `(D, D)`.
- The diagonal of a non-square matrix is `min(N, M)`, and an offset
    diagonal is clamped at zero; neither is spelled over names, so
    they are a `?U` unless the sizes are literals.
- Each `np.unique` call has its own `?U`. `classes = np.unique(y)` and
    `_, counts = np.unique(y, return_counts=True)` are two sizes, and so
    is the length of a list appended to once per class. A return that
    declares one free name for both (`F64["n_classes d"]` and
    `F64["n_classes"]`) is reported; say they are one with a `cast` on
    one of them.
- A symbolic subtraction assumes the axis is long enough. `a[1:]` is
    `(N-1,)` and `np.diff(a)` is `(N-1,)`, but numpy stops at zero: on an
    empty axis both are `(0,)`, not `(-1,)`. The oracle counts a dim
    that comes out negative as a known gap.
- Sizes that differ only by a factor are not reported outside
    `reshape`: `2*M` and `M` are equal at `M == 0`, so `np.vdot` of
    `(2, M)` and `(M,)` is not an error. `reshape` reads totals up to a
    zero factor (`(2*N,)` to `(3, N)` is an error).
- A `reshape` whose totals are neither proven equal nor proven
    different is not reported, and its result is the requested shape
    (issue 413): `(B, N, M)` to `(N, M)` is `(N, M)`, though it runs
    only when `B` is 1. For other sizes numpy raises, so the code after
    the call never sees another shape.
- At a call, a formula parameter is solved when the argument gives a
    whole linear answer: `"N+1"` given `M+3` binds `N` to `M+2`, and
    `"2*N"` given `2*M+4` binds it to `M+2`. `"2*N"` given `M` does
    not (M need not be even), and the return dims that need `N` are
    unknown. So is a result dim that would be spelled exactly like one
    of the callee's own formula parameters over the same module-level
    name: `def g(x: F64[N], y: F64["N+1"]) -> F64[N]` called with an
    `N+1`-sized `x` returns an unknown size, not `N+1`. A formula
    parameter whose names another parameter gives is held to them
    (`F64[5]` and `F64[4]` for `x` and `y` is `N = 5 ... makes N+1 equal
    6, not 4`, issue 358); a formula against a size with an unknown in
    it, or a factor apart (`2*N` against `N`), is not reported.

## Dynamic shapes and dtypes

- Dynamic shapes (`np.zeros((n, 3))`) cannot be proven wrong, so they are
    left alone. Unknown is not an error. A builder (`zeros`/`ones`/`empty`/
    `full`, `*_like(shape=...)`) keeps the literal dims of a tuple
    display next to plain `int` ones: `np.zeros((n, 3))` is
    `tuple[int, Literal[3]]`, also once assigned. A dynamic size in a
    directly returned value (or in an unannotated local it is returned
    through) is `Any` there instead, so it fits a declared named size
    (issues #269/#271); annotated locals, attribute or destructured
    targets, and `yield`ed values keep the precise type and still check. A sampler's
    mixed `size=` is mixed the same way (`size=(m, t)` is `(M, int)`),
    except as the whole value of a name, attribute or global bound more
    than once: there it keeps the stubs' `tuple[Any, ...]`, so a name
    first bound to `(n, 3, 4)` can be rebound to `size=(n, d, 4)`. A
    draw inside a larger expression (`x = rng.normal(size=(n, d)) * 2`)
    is still `(N, int)`, so it cannot rebind such a name. The builders
    have no such exception: `x = np.zeros((n, 3, 4))` then `x =
    np.zeros((n, d, 4))` with `d: int` is refused. A
    `reshape` from an input with no literal axis (`x.ravel().reshape(n,
    d)`) makes its `int` sizes unknown so that such a rebinding fits; named target
    sizes stay (with `n: N`, `h: H` it is `(N, H)`, issue 333). Most of the
    solver does not read `int` dims. The exceptions: `reshape` keeps the literal sizes
    it is asked for whenever one of them is a plain `int` or the input's
    shape cannot be read (`x.reshape(-1, 3)`, `x.reshape(n, 3)` and
    `x.reshape(x.shape)` are `tuple[int, Literal[3]]`; a `-1` next to an
    `int` size is unknown, so `x.reshape(n, -1)` is `tuple[int, Any]`, and
    so is an `int` target size on an axis where the input had a literal:
    `x.reshape(-1, d)` is `tuple[Any, Any]`); `gradient` along one axis
    keeps the operand's type and still checks the axis;
    `np.dot`/`np.matmul`/`@` take an `int` dim as matching and keep the outer
    dims (`(n, 3)` by `(3, 3)` is `tuple[int, Literal[3]]`, while 3 against
    4 is an error as for literal shapes; an `int` dim landing on an axis
    where an operand has a literal turns unknown, so `(n, 3)` by `(3, k)`
    is `tuple[Any, Any]`). Next to named dims it is the same rule:
    `(N, int) @ (int, H)` is `(N, H)` and `(int, N) @ (N, M)` is `(int, M)`
    (issue 333, `tests/fixtures/matmul_int_dim_ok.py`); `linalg.svd` and
    `linalg.qr` read an `int` dim as a size too; `.T`, `transpose`,
    `swapaxes`, `moveaxis`, `rollaxis`, `matrix_transpose` and `rot90`
    move the literal with its axis, `pad` and `diff` change it in place
    and leave an `int` axis `int`, and a `keepdims` reduction leaves 1 on
    its axis (`np.swapaxes(x, 0, 1)` of `(int, 3)` is `(3, int)`,
    `x.sum(axis=1, keepdims=True)` is `(int, 1)`, issue
    [#187](https://github.com/sofeikov/numty/issues/187));
    arithmetic, comparisons, `&`, `|` and `^` between two arrays keep the
    rank, make each `int` axis unknown and still check the named axes
    (`a[:, 1:] | a` with `a: Bool[int, N]` is `N-1 vs N`);
    `np.searchsorted(a, v)` and `a.searchsorted(v)` have the shape of `v`
    as it stands.
    Other ops on such an array (or on one annotated that way) use numpy's
    stubs. Shape-keeping ones (arithmetic, `astype`, `copy`, `flip`, sorts
    along an axis, ...) keep the literal. For the rest the stubs' answer turns
    unknown (`Any`) at its literal dims, because the stubs could leave
    them on the wrong axis, and at its `int` dims on axes where an
    operand had a literal (`np.resize(x, x.shape)` is `tuple[int, Any]`,
    not `tuple[int, int]`). Unknown still fits where the literal was
    expected, so every rebinding in `tests/fixtures/mixed_rebind_ok.py`
    type checks. Later stub ops on such a result may answer
    `ndarray[Any, Any]`, losing the dtype as well. Since the ops above
    give the exact shape, rebinding a name to a result of another shape
    (`e = np.zeros((n, 3))` then `e = e.T`, `e = np.moveaxis(e, 0, 1)` or
    `e = np.pad(e, 1)`) is an `[assignment]` error under default mypy, as
    it already was for all-literal shapes. With the recommended
    `allow_redefinition = True` it checks clean, in a loop too (see
    `tests/fixtures/rebind_allow_ok.py`); otherwise bind the result to a
    new name.
    Written inline as an argument whose expected literal differs, a
    builder falls through to numpy's catch-all overload and goes
    unchecked, as before. Assign it to a name first to have it checked.
- An explicit `dtype=` is honored when it resolves (`np.float32`,
    `np.float64`, `"float64"`, bare `int`/`float`/`bool`, ...); exotic
    forms bail out. Same for unknown `keepdims`.
- A zero-size builder that is a whole branch of a conditional (`A2 =
    f(A) if A is not None else np.zeros((0, 0))`, scipy's
    `abcd_normalize`) has `int` sizes where it has 0s (`np.zeros((0, 3))`
    is `(int, 3)`): such code tells the
    stand-in apart later by `.size == 0` or an `or` over its sizes, which
    numty does not follow, and a literal `(0, 0)` member would not fit a
    declared `F64[N, N]` (issue 349). Only a conditional that is the value
    of an assignment, a `return` or an expression statement is seen.
- Some answers stay looser than numpy's, so real code keeps checking
    (issues 350, 351, 360): `np.linalg.eigvals` checks squareness but
    keeps the stubs' type (its dtype depends on the data, and `r =
    min(abs(real(vals))); r = 1.0` relies on the stubs' answer);
    `np.isreal` and `np.iscomplex` are not hooked (a selection by them
    makes `np.arange` over its count give numpy integers that a `list[int]`
    refuses); `sliding_window_view` with a size window leaves the
    shortened axis `int`; `np.concatenate` of one array leaves a product
    of two names unknown; a size written `n ** 2` stays `int`; `np.array`
    of a display, a repetition or a scalar keeps the stubs' answer as the
    value of a local, an attribute or a module name bound again. An
    attribute counts as bound again only by another binding in its own
    class or outside every class: a subclass or another class setting
    `obj.Q` is not seen, and mypy's own `[assignment]` error stays.

## Aliases and masked arrays

- A numpy function held in a local or module-level variable is
    followed (`op = np.sum; op(a, axis=0)`). One held in a class or
    instance attribute (`self.op(a)`), passed as a `Callable`
    parameter, or wrapped (`functools.partial(np.sum, axis=0)`) keeps
    the stubs' answer.
- `numpy.ma` support is the `MaskedArray` type: its constructor, its
    methods and numpy functions given one follow the ndarray rules. The
    `np.ma.*` functions (`np.ma.sum`, `np.ma.where`, ...) keep the
    stubs' answer, the mask is not checked against the data, and a
    `dtype=` in the constructor leaves it to the stubs. A shape error in
    a `MaskedArray` operator draws mypy's `Unsupported operand types`
    next to ours (the suppression of that duplicate covers ndarray's
    operators only).

## Rank polymorphism (`*Ts`)

- Rank-polymorphic helpers (`(..., 2)` → `...`) spell the shape
    through `FlexArray` with one `*Ts` signature: each signature carries
    two `type: ignore[type-var]` notes (the `tuple[int, ...]` stub bound
    cannot see through an unsolved `*Ts`), while bodies and call
    sites check fully. A builder or `reshape` fed a `*Ts` shape
    (`np.zeros((n, *x.shape[1:]))`, `np.zeros(shape + (k,))` with
    `shape: tuple[*Ts]`) needs none. The familiar heads need none of these: they mark
    their `*Ts` int-only. mypy itself rejects `shape[1:]` on a bare
    `(*Ts,)` (ambiguous variadic slice); name the leading axis. A provable `*Ts` error may draw the stubs' own echo next
    to ours (an `[index]` complaint on unpack shapes); ours names the
    axis, the size, and the `(*Ts, ...)` shape.
- Rank arithmetic over `*Ts` never reorders the unknown block:
    `transpose`/`.T` bail out (no annotation can spell its reversal),
    explicit transpose axes bail, and a `reshape` `-1` bails because the
    inferred dim would absorb the `*Ts` product. A non-ellipsis index that reaches
    past the known prefix bails — rank-generic bodies spell the ellipsis
    (`a[:, ..., None, :]`); a `1` that aligns against `*Ts` from the
    wrong side bails for the same reason. The rules that take `*Ts`
    (shaperules' runs of axes) are broadcasting, `matmul`, the
    reductions, `swapaxes`, `moveaxis`, `expand_dims`, `stack` and
    `concatenate`; each answers only where its axes come before `*Ts`
    or after it. `matmul` needs two known trailing dims on each operand
    over `*Ts`; a vector over `*Ts` bails. `squeeze`, `tile`, `repeat`,
    `pad`, `diff` and the other products (`dot`, `tensordot`) keep the
    stubs' answer over `*Ts`.

## Unions and unpacking

- A test on `.ndim` narrows a union of ranks only as `x.ndim == c` or
    `x.ndim != c` (and `len(x.shape) == c`), where mypy narrows
    ([#354](https://github.com/sofeikov/numty/issues/354), see
    [Unions](../guide/unions.md#narrowing-on-ndim)). Ordering tests
    (`x.ndim < 2`), `np.ndim(x)`, and a local holding the rank do not
    narrow. A parameter lifted in place (`x = x[np.newaxis, :]`) keeps
    its declared union, so the assignment is refused and the lift is not
    checked. `np.atleast_1d/2d/3d` of a union or of a list of arrays keep
    the stubs' answer. `np.asarray` of a union with a scalar member gives
    a 0-d member only as the value of a local bound once
    ([#414](https://github.com/sofeikov/numty/issues/414)); `np.array([v])`
    of a union `v` keeps the stubs' answer, as code that tests the
    result's `.ndim` also uses the union `v` was computed from, which
    that test does not narrow.
- Union-typed array inputs (`(N, K, M) | (N, 1, M)`) distribute per
    member: each member solves with the full solver and the results
    union. Members pair index-wise (exact for co-derived unions);
    unrelated unions of different member counts, and dunder ops with
    two different unions on both sides (mypy matches those
    cartesianly), bail out instead of guessing; one variable on both
    sides (`u + u`) pairs index-wise. A union with a Python or NumPy
    scalar or with `Any` (`F64[M] | float`, `float | int`,
    `F64[M] | Any`) distributes too when it is the only union among
    the operands; `F64[N] | None` distributes in
    `np.average(weights=...)` and at calls of user functions
    ([#331](https://github.com/sofeikov/numty/issues/331)). Other
    optional arguments of NumPy calls still keep the stubs' answer.
- A union actual at a call of a user function is checked per member
    for the call-site conflict and the `numty-names` binding report;
    the return is mypy's own solve of the whole union, not a union of
    per-member returns.
- In a loop body, the joins that grow a size (`concatenate`, the
    stacks, `append`) do not distribute over a union: mypy stops
    re-checking the body after a few passes, so a growing accumulator
    would be cut off at the last pass. Ops that distribute elsewhere
    (indexing, `x[1:]` in a loop) have the same cut-off and are not
    widened either.
- Heterogeneous unpacking (`a, b = (f(p) for p in (p1, p2))` with
    different shapes) assigns the whole union to every name — genexp,
    list comprehension, `tuple(...)`, starred targets, and `map` (which
    dissolves to `Any`) all behave this way. The body still checks per
    member; per-name precision needs the tuple display (or
    `python -m numty_codmod --unpack-displays`, which unrolls mapped comprehensions
    over bare names to the display).

## Named sizes and index positions

- Different TypeVars (`N` vs `M`) are never a provable conflict, even
    when provably different at a call site — only same-name TypeVars are
    unified. The `numty-names` code, on by default since
    [#327](https://github.com/sofeikov/numty/issues/327), reports them
    inside a generic body as a likely mistake, not a proof; with it off
    they meet silently (see [Error codes](../reference/error-codes.md)).
- A test on a size's value narrows it only where the test is `E == 1`
    (or `E != 1` with the branch that leaves) and certainly holds: the
    branch of an `if`, the code after an `assert`, the rest of the block
    after `if E != 1: raise`
    ([#404](https://github.com/sofeikov/numty/issues/404), see
    [Error codes](../reference/error-codes.md#a-size-a-test-has-fixed-at-1)).
    Other values (`n == 2`), comparisons (`n > 1`), a test reached only
    through a value it built (`[(1, k)] if n == 1 else [(n, k)]`), and a
    `while` condition are not read. A call between the test and the use
    that changes the tested attribute (`self.reset()`) is not seen.
- Index *positions* are tracked through `Index[P, N]`, which records
    that an int array's values index size P. A recorded size above the
    indexed axis errors as `[numty-axis]` when the overrun is certain
    (`arange(5)` on a size-3 axis, an `argsort` of `N+1` values on an
    axis of `N`). A possible overrun (`searchsorted` positions on `N+1`
    over `N`) and a different named size (positions on M over N) are
    `numty-names` reports (on by default) and are silent with
    `disable_error_code = numty-names`. Producers record the fact themselves when the values are
    certainly positions (`argmin`/`argmax` and the `nan` twins,
    `argsort`/`argpartition` on one known axis with a 1-d result,
    0-based `arange`, 1-d `flatnonzero`, per-member `nonzero`/`where`,
    `searchsorted`). Everything else stays silent: multi-dim results,
    records flowing through value-preserving ops (`reshape`, `astype`,
    arithmetic), cross-module uses, ambiguous records (two producers on
    one line with same-shaped results), unions that disagree, and scalar
    positions (a `-1`-for-none sentinel is not tracked).
- A size that is a sum of values is not followed. `np.repeat(x, counts)`
    with an array of counts has `sum(counts)` entries: a plain `int`.
    That the counts sum to a named size is the author's to state, with
    an annotated local or the declared return (`per_entry: F64[N] =
    np.repeat(peak, lengths)`); it is not checked. With it, "reduce per
    run, then spread back per entry" is checked: the line that forgot
    the `np.repeat` assigns a per-run size where `N` is declared
    ([#289](https://github.com/sofeikov/numty/issues/289),
    `tests/fixtures/repeat_counts.py`). A runtime check is
    [#17](https://github.com/sofeikov/numty/issues/17).
- Index positions are best-effort by design. A certain overrun errors
    by default (`arange(5)` on a size-3 axis); a possible one
    (`searchsorted` positions on `N+1` over `N`) and a
    different named size are `numty-names` reports and are silent
    with that code off, including at a same-module plain call (an actual
    recorded on N passed where the formal declares `Index` on P,
    `tests/fixtures/bad_index_callsite.py`). Records come from the
    `Index[P, N]` annotation (resolved off the enclosing function, so
    two parameters on one `def` line stay distinct) and from producers
    whose values are certainly positions. Everything else stays silent:
    multi-dim results, records flowing through value-preserving ops
    (`reshape`, `astype`, arithmetic) or a rebinding (`clip`, `- 1`
    clear the record), cross-module or method calls, keyword arguments,
    aliases (`R = Index[P, N]`), ambiguous records (two producers on
    one line with same-shaped results), unions that disagree, and scalar
    positions (a `-1`-for-none sentinel is not tracked)
    ([#285](https://github.com/sofeikov/numty/issues/285),
    [#286](https://github.com/sofeikov/numty/issues/286),
    [#287](https://github.com/sofeikov/numty/issues/287)).

## Annotations and integer bookkeeping

- A test on a shape does not narrow it. In `if scores.shape[1] == 1:
    return scores.reshape(-1)` the reshape is still `(k*n,)`, and
    `assert out.shape[1] == means.shape[0]` does not make an unknown
    `?U` the parameter's `c`: mypy has no plugin hook for narrowing on
    a condition. Write what the branch knows (`scores[:, 0]` is `(n,)`),
    or check at runtime with
    [`narrow(out, witness)`](../guide/runtime.md) or `typing.cast`
    ([#17](https://github.com/sofeikov/numty/issues/17),
    [#306](https://github.com/sofeikov/numty/issues/306)).
- A list holds one item type, so its items share their sizes:
    `list[F64[N, int]]` says every item has `N` rows, and per-layer
    sizes (an MLP's `coefs_`, layer `i` mapping `H_i` to `H_{i+1}`)
    have no spelling. A fixed depth can be a tuple of heads
    (`tuple[F64[I, H], F64[H, O]]`); a variable depth stays
    `list[F64[int, int]]`, and the layer loop is checked for rank and
    dtype only ([#28](https://github.com/sofeikov/numty/issues/28)).

- Bare ints are rejected in alias definitions by mypy itself, before
    any plugin runs (`Mat34 = F64[3, 4]` errors exactly like
    `X = list[3]` does). Spell the sizes with `Literal`
    (`Mat34: TypeAlias = F64[Literal[3], Literal[4]]`, or the PEP 695
    `type` form); uses then check and infer exactly.
- A builder reads a local bound to a sum (`m = n + 1`) but not one
    bound to a product (`kp = k * p`), which a free name of the return
    may stand for (issue 359).
- Integer bookkeeping on a *symbolic* dim keeps the dim, like plain
    mypy for generic containers (`n = x.shape[0]` infers `N`, so
    `n //= 2` is an error). Concrete dims widen to `int` (keeping the
    value for direct uses like `reshape(x.shape[0], 3)`). `len()` and `.size` of a selection
    count are plain `int`; a size a call chose for a name of its return
    (`?K@14`) stays, as `.shape[0]` keeps every unknown (issue 359). On a
    union, an axis where the members differ keeps each member's size
    (`U.shape[0]` of `(N, N) | (0, 0)` is `N | Literal[0]`, of
    `(3, 2) | (4, 2)` is `Literal[3, 4]`), so a local taken from it does
    not widen either, while an axis with one int on every member widens
    as usual. For a loop counter over a symbolic
    axis, write `int(...)` explicitly (`n = int(x.shape[0])`). In array
    arithmetic such a size is a Python `int` scalar: `X @ X.T / X.shape[0]`
    keeps `(N, N)` like `/ float(X.shape[0])` does.

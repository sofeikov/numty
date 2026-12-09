# One signature, every rank

The headline: rank-generic helpers with no overloads, no per-rank copies. mypy solves `*Ts` from each call site, and the body checks once, rank-generically:

```python
from typing import Literal
from typing_extensions import TypeVarTuple, Unpack
from numty import FlexArray

Ts = TypeVarTuple("Ts")

def squared_norm(
    v: FlexArray[tuple[Unpack[Ts], Literal[2]], np.dtype[np.float64]],  # type: ignore[type-var]
) -> FlexArray[tuple[Unpack[Ts]], np.dtype[np.float64]]:  # type: ignore[type-var]
    return v[..., 0] ** 2 + v[..., 1] ** 2

squared_norm(np.zeros((5, 7, 2)))  # (5, 7)
squared_norm(np.zeros((5, 2)))     # (5,)
squared_norm(np.zeros((5, 7, 3)))  # error: expected (..., 2), got (..., 3)
```

Two honest `type: ignore[type-var]` notes per signature (NumPy's stubs bind the shape to `tuple[int, ...]`, which an unsolved `*Ts` cannot satisfy) buy all of this. Inside, `*Ts` goes into shaperules' rules as a run of axes: one tuple of sizes of any length, the same wherever `*Ts` appears. A rule answers when the axes it needs come before `*Ts`, counted from the front, or after it, counted from the back, and its answer holds for every batch shape. So broadcasts (`(*Ts, K)` with `(K,)` or `(*Ts, 1)` is `(*Ts, K)`), `matmul` on stacks of matrices (`(*Ts, N, K) @ (K, M)` is `(*Ts, N, M)`), `dot`, `inner`, `vecdot` and `tensordot` where the axes they sum come after `*Ts` (`np.dot` of `(*Ts, K)` and `(K, M)` is `(*Ts, M)`, and of `(*Ts, 3)` and `(4, 5)` an error), reductions and `argmax` along an axis outside `*Ts` (`.all(axis=-1)` on `(*Ts, 2)` is `(*Ts,)`), `swapaxes`, `moveaxis`, `matrix_transpose` and `expand_dims` (`x.swapaxes(-1, -2)` on `(*Ts, N, K)` is `(*Ts, K, N)`), and `stack` and `concatenate` along an axis outside `*Ts` (`(*Ts, 2*K)` for two `(*Ts, K)` along -1) all keep `*Ts`; `stack` or `concatenate` of `(*Ts, K)` with `(*Ts,)` is an error, since the ranks differ at every length of `*Ts`. Ellipsis indexing (`v[..., 0]` on `(*Ts, 2)` is `(*Ts,)`, and out-of-range indices still error against the known suffix), unary ufuncs, `astype`/`asarray`, `.shape`, `where`/`clip` and comparisons do too, and so does leading `None`/slice indexing without an ellipsis (`v[0]` on `(5, *Ts, 7)` is `(*Ts, 7)`). `reshape` over `*Ts` returns the spelled target as-is (`(*Ts, 2, 3)` to `(6,)`), and `transpose`/`.T` over `*Ts` bails out instead of claiming an order no annotation can spell. Anything that would need the unknown length or order — several array indices or an integer beside one (numpy may move their block to the front), an index reaching into `*Ts` itself, reducing or joining along an axis inside `*Ts`, explicit transpose axes, a `-1` that would absorb `*Ts` — bails out instead of guessing. A lone integer array or boolean mask on the known prefix gathers in place (`frames[idx]` on `(total, *Ts)` is `(K, *Ts)`), and so does one block of index arrays and integers right after a leading ellipsis (`c[..., ii, ii]` on `(*Ts, K, K)` is `(*Ts, K)`). `einsum` reads `*Ts` inside `...` when every operand has the same dims there (`"...j,...k->...jk"` on `(*Ts, K)` is `(*Ts, K, K)`). A settled axis that never fits is an error (`(*Ts, 2)` against `(2, 3)`). A broadcast that runs only for some batch shapes is the `[numty-names]` report: two operands over one `*Ts` with different counts of axes after it (`(*Ts,)` against `(*Ts, K)`, a forgotten `[..., np.newaxis]`), two different TypeVarTuples, or an axis of `*Ts` against a named size (`(*Ts, K)` against `(K, M)`), as `(B,)` against `(B, K)` runs only when `B` and `K` agree. With the code off the result has an unknown rank and keeps its dtype. A bare `shape: tuple[*Ts]` fits `np.zeros`, `np.ones`, `np.empty`, `np.full` and `reshape`, with or without more sizes (`np.zeros(shape + (k, k))` is `(*Ts, K, K)`).

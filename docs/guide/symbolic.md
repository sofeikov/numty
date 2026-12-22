# Symbolic arithmetic

One signature, no annotations in the body. Every comment below is the shape numty infers, as a formula over the names in the signature:

```python
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numty import F64, I64

def features(
    signal: F64["batch time"],
    image: F64["batch chan height width"],
    offsets: I64["batch+1"],
) -> None:
    np.diff(signal, axis=1)                     # (batch, time-1)
    np.fft.rfft(signal, axis=1)                 # (batch, time//2+1), complex128
    sliding_window_view(signal, 5, axis=1)      # (batch, time-4, 5)
    np.pad(signal, ((0, 0), (2, 2)))            # (batch, time+4)
    np.concatenate([signal, signal], axis=1)    # (batch, 2*time)
    image.reshape(image.shape[0], -1)           # (batch, chan*height*width)
    np.diff(offsets)                            # (batch,)
    signal[:, 1:] - signal[:, :-1]              # (batch, time-1)
    signal[:, 1:] - signal                      # off by one
```

```text
error: broadcast shapes disagree at trailing axis 0: time-1 vs time (shapes (batch, time-1) vs (batch, time))  [numty-broadcast]
```

`batch`, `time`, `chan`, `height` and `width` are never declared: the strings mint them. The sizes are unknown until the function is called, and the off-by-one on the last line is still an error, because `time-1` cannot equal `time` whatever `time` is.

## What is tracked

Sizes stay exact through arithmetic, and a mismatch is reported with the formulas.

- **Operations that change a size:**
    - `repeat` and `tile` multiply (`N*2`).
    - `pad` adds (`N+2`).
    - `convolve` adds the lengths (`N+M-1`).
    - `rfft` halves (`N//2+1`). An `n=` that is a size gives that size (`fft(x, n=m)` is `(B, M)`, `rfft(b, n=m)` is `(M//2+1,)`, `fft(b, n=2 * len(b))` is `(2*N,)`), and a plain `int` one gives an `int` axis.
    - `split` divides (`N//2`). `a, b = np.array_split(x, 2)` gives the longer part first: `(N+1)//2`, then `N//2`.
    - The parts of a size add up to it again: `np.concatenate([x[::2], x[1::2]])` of `F64[N]` is `(N+1)//2 + N//2`, which is `N`.
- **Products of names** stay products (`H*D`, `C*H*W`). Flattening `(B, C, H, W)` with `-1` gives `(B, C*H*W)`, `(N, K)` reshaped to `(N, -1)` gives `(N, K)`, and the reshape back is proven by commutativity.
- **Products of sums** multiply out: `(m + 1) * (n + 1)` on sizes `M` and `N` is `M*N+M+N+1`, and flattening `(N+1, 2)` gives `(2*N+2,)`.
- **`reshape`** proves `N*2` equal to `2*N` and fills a `-1` by exact division. A target may be written as arithmetic over known sizes: `x.reshape(x.shape[0] * x.shape[1], -1)` on `(N, M, K)` is `(M*N, K)`, and `2 * n`, `n + 1` and `n // 2` are read the same way.
- **`sliding_window_view`** puts the window after the shortened axes (`N-w+1`, for symbolic sizes too; with a literal window this is the convolution output size).
    - A window that is a size (`w.shape[0]` of `(W,)`) is `W` on the window axis and leaves the shortened axis `int`. Code pads the input to a size with its own name first (`n_padded`, really `n + w - 1`), and `n_padded - W + 1` would not be `n`.
    - An `int` window keeps the rank, with `int` sizes.
- **`max` and `min`** of sizes are sizes (issue 582): `np.arange(max(m, n))` on sizes `M` and `N` is `(max(M, N),)`, and so is `max(len(a), len(b))`. Its slice `[:m]` is `(M,)`, as of any axis, and a call puts its arguments' sizes in: `max(M, N)-1` is `6` for arrays of 3 and 7. An argument another bounds is dropped (`max(N, N+1)` is `N+1`), and a constant all arguments share comes out (`max(len(a) - 1, len(b) - 1)` is `max(M, N)-1`). A `max` or `min` that could be below 0 is not read (`max(M-N, N-M)`). A local `k = max(m, n)` stays `int`, as a local product does.
- **Annotations** take the same formulas: `I64["N+1"]` is one more than `N`.
    - Accepted for each axis: names and integers with `+`, `-`, `*`, `//` by a positive integer, parentheses, and `max(...)` or `min(...)` of two or more: `N+1`, `2*N`, `N+M`, `C*D`, `(C+1)*D`, `N//2+1`, `max(M,N)-1`, and constants (`"5"` is `Literal[5]`). A formula is one word, so it has no space outside parentheses (`max(M, N)-1` is one word).
    - An annotated formula is the size the solver infers for the same code: `ravel` of `F64[C, D]` checks against `F64["C*D"]`, `rfft` of `F64[N]` against `F64["N//2+1"]`, and `np.kron` of `(D, D)` and `(C+1, C+1)` is reported against `F64["C*D", "C*D"]` (it is `C*D+D`).
    - Anything else (`N/2`, `N**2`, `N//M`) is an error, not a silent `Any`.
    - At a call, a formula of one name solves it (`N+1` given 6 is 5). A product solves its last name once the other arguments bind the rest: `unflat(p: F64["C*D"], c: C) -> F64[C, D]` called with an `F64[12]` and `3` is `(3, 4)`, and with `w.ravel()` and `w.shape[0]` of `F64[C, D]` it is `(C, D)`. Nothing is solved from a name in a division or a `max`. A formula whose names are all bound is compared, whatever the order of the parameters: `p: F64["C*D"]` beside `w: F64[C, D]`, or beside `c: C, d: D`, is reported for an `F64[13]` and sizes 3 and 4.
    - Offsets and lengths check both ways with no `type: ignore`: `np.diff` of `I64["N+1"]` is `I64[N]`, and `np.concatenate([[0], np.cumsum(lengths)])` of `I64[N]` is `I64["N+1"]`.

## What that unlocks

Code that failed before, exact now:

```python
def f(u: F64[N], w: F64[N, K]) -> None:
    n: N = u.shape[0]
    # Was: "reshape changes total size: 1 -> 2". Now: exact F64[2, N].
    r: F64[2, N] = np.reshape(np.repeat(u, 2), (2, n))
    # -1 divides the canonical product (N*2 / 2 = N); the quotient
    # contracts exactly downstream. Was: bailed to Any.
    t = np.reshape(np.repeat(u, 2), (2, -1))
    m: F64[2, K] = np.dot(t, w)
    # rfft on symbolic input claimed (N,) — silently wrong.
    # Now: (N//2+1), and it participates in checks.
    s = np.fft.rfft(u)
```

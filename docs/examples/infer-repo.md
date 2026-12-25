# Inferring a whole repo: NumPy, JAX and PyTorch

Hand-annotating an existing numerical codebase one function at a time takes effort before the first bug is caught. `numty_infer` does the first pass across a repository with **pure deterministic static analysis — no LLM, no heuristics, no guessing**: it harvests array ranks and dtypes at cross-file call sites, solves the exact axis algebra with [shaperules](https://sofeikov.github.io/shaperules/) `sr.requires`, splices the inferred heads in, and verifies the result with `mypy`.

## 1. Three-file NumPy project, zero annotations

Start with three unannotated files — `layers.py`, `model.py`, and `train.py` — importing nothing from `numty`:

```python title="layers.py"
import numpy as np


def linear(x, w, b):
    return x @ w + b
```

```python title="model.py"
import numpy as np
from layers import linear


def mlp(x, w1, b1, w2, b2):
    h = np.maximum(linear(x, w1, b1), 0.0)
    return linear(h, w2, b2)
```

```python title="train.py"
import numpy as np
from model import mlp


def step():
    x = np.zeros((32, 16), dtype=np.float32)
    w1 = np.zeros((16, 8), dtype=np.float32)
    b1 = np.zeros((8,), dtype=np.float32)
    w2 = np.zeros((8, 4), dtype=np.float32)
    b2 = np.zeros((4,), dtype=np.float32)
    return mlp(x, w1, b1, w2, b2)
```

Run `numty_infer` on the directory — no `--default-dtype` needed because `train.py` fixes `float32` at the call site:

```sh
python -m numty_infer src/ --verify
```

Over three fixed-point rounds (`train.py` → `model.py` → `layers.py`), `numty_infer` harvests the call-site ranks and dtypes, inlines `linear` inside `mlp`, unifies the shared hidden dimensions `m`, `k`, and `p`, and produces a verified diff:

```diff
--- a/layers.py
+++ b/layers.py
@@ -1,5 +1,8 @@
 import numpy as np
+from typing import TypeVar
+from numty import F32
+k = TypeVar("k", bound=int)
 
 
-def linear(x, w, b):
+def linear(x: F32["n m"], w: F32["m k"], b: F32[k]) -> F32["n k"]:
     return x @ w + b
--- a/model.py
+++ b/model.py
@@ -1,7 +1,11 @@
 import numpy as np
 from layers import linear
+from typing import TypeVar
+from numty import F32
+k = TypeVar("k", bound=int)
+p = TypeVar("p", bound=int)
 
 
-def mlp(x, w1, b1, w2, b2):
+def mlp(x: F32["n m"], w1: F32["m k"], b1: F32[k], w2: F32["k p"], b2: F32[p]) -> F32["n p"]:
     h = np.maximum(linear(x, w1, b1), 0.0)
     return linear(h, w2, b2)
```

Prefer not to touch `.py` files? `--stubs stubs/` writes standalone `.pyi` files instead:

```python title="stubs/layers.pyi"
from typing import Any, TypeVar
from numty import F32
k = TypeVar("k", bound=int)

np: Any

def linear(x: F32["n m"], w: F32["m k"], b: F32[k]) -> F32["n k"]: ...
```

The other names of the module, here `np`, are there as `Any`. Then check the callers with `MYPYPATH=stubs:src mypy app.py`. Do not name the files of `src/` themselves: mypy reads a file on its command line in place of its stub.

## 2. Catching a real cross-file bug with `--rollback`

Now suppose `train.py` had a transposed second weight matrix (`w2 = np.zeros((4, 8), dtype=np.float32)` instead of `(8, 4)`):

```sh
python -m numty_infer src/ --in-place --verify --rollback
```

`numty_infer` still infers `mlp` from its body (`w1: F32["m k"]`, `w2: F32["k p"]`, `b2: F32[p]`). When `--verify` runs `mypy` on the candidate repo, `train.py` fails immediately:

```text
train.py:11: error: call-site shape conflict for 'k': 8 (argument 'w1', axis 1) vs 4 (argument 'w2', axis 0)  [numty-callsite]
train.py:11: error: call-site shape conflict for 'p': 8 (argument 'w2', axis 1) vs 4 (argument 'b2', axis 0)  [numty-callsite]
```

Because `--rollback` is on, `numty_infer` reports those diagnostics to stderr, rolls back only `model.py:mlp` so the repo stays green under `mypy`, and keeps the verified annotation on `layers.py:linear`.

## 3. JAX (`@jax.jit`, `numty.jax`, 0-d reductions)

The same command detects JAX automatically from `@jax.jit`, `jax.numpy`, `jax.nn`, and `jax.random`:

```python title="jax_model.py"
import jax
import jax.numpy as jnp


@jax.jit
def loss(x, w, b):
    probs = jax.nn.softmax(x @ w + b, axis=-1)
    return jnp.sum(probs)


def run(key):
    return loss(
        jax.random.normal(key, (32, 16)),
        jax.random.normal(key, (16, 4)),
        jnp.zeros((4,)),
    )
```

```diff
--- a/jax_model.py
+++ b/jax_model.py
@@ -1,9 +1,12 @@
 import jax
 import jax.numpy as jnp
+from typing import TypeVar
+from numty.jax import F32
+k = TypeVar("k", bound=int)
 
 
 @jax.jit
-def loss(x, w, b):
+def loss(x: F32["n m"], w: F32["m k"], b: F32[k]) -> F32[()]:
     probs = jax.nn.softmax(x @ w + b, axis=-1)
     return jnp.sum(probs)
```

Notice JAX's dialect rules: `jax.random.normal` and `jnp.zeros` default to `F32` (unless `JAX_ENABLE_X64=1`), and the full `jnp.sum(probs)` returns a 0-d JAX array `F32[()]`, not a Python scalar.

## 4. PyTorch (`nn.Module`, `view`/`permute`/`transpose`, residual guards)

PyTorch code uses `torch.nn.Module.forward`, `x.size()`, `view`, `permute`, 2-axis `transpose(1, 2)`, and `torch.nn.functional`:

```python title="torch_model.py"
import torch
import torch.nn as nn
import torch.nn.functional as F


class Head(nn.Module):
    def forward(self, x, w):
        b, t, d = x.size()
        h = x.view(b, t, 4, -1).permute(0, 2, 1, 3)
        return F.relu(h.transpose(1, 2).reshape(b, t, d) @ w)


def run():
    head = Head()
    return head(torch.randn(8, 16, 64), torch.randn(64, 32))
```

Running `python -m numty_infer --show-guards torch_model.py`:

```diff
--- a/torch_model.py
+++ b/torch_model.py
@@ -1,10 +1,11 @@
 import torch
 import torch.nn as nn
 import torch.nn.functional as F
+from numty.torch import F32
 
 
 class Head(nn.Module):
-    def forward(self, x, w):
+    def forward(self, x: F32["b t d"], w: F32["d n"]) -> F32["b t n"]:
         b, t, d = x.size()
         h = x.view(b, t, 4, -1).permute(0, 2, 1, 3)
         return F.relu(h.transpose(1, 2).reshape(b, t, d) @ w)
```

```text
torch_model.py:7: note: Head.forward requires d % 4 == 0; b*t >= 1 and 4*b*t*(d//4) == b*t*d
```

Every example on this page is pinned verbatim by [tests/test_infer_docs.py](https://github.com/sofeikov/numty/tree/main/tests/test_infer_docs.py). See [Inferring annotations](../guide/infer.md) for all CLI flags and details.

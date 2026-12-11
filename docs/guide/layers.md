# Stateful layers and models

numty checks shapes across layer construction, stored weights, and forward calls — turning checking from function-level to model-level across PyTorch, NumPy, and JAX.

## PyTorch `nn.Module` (zero extra syntax)

PyTorch's stubs declare stateful layers (`nn.Linear`, `nn.Conv2d`, `nn.Embedding`, `nn.Sequential`, ...) with no type parameters, so mypy alone drops all constructor sizes. With the numty plugin enabled, constructor calls return phantom generic carriers (`numty.torch.Linear`, `numty.torch.Conv2d`, `numty.torch.Sequential`, ...) that subclass the real `torch.nn` classes under `TYPE_CHECKING` and preserve sizes through `self.<layer>` assignments and calls.

Monomorphic `nn.Module` classes need no `Generic[...]` boilerplate at all:

```python
import torch
from torch import nn
from numty.torch import F32


class TinyCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(256, 10),
        )

    def forward(self, images: F32["batch 3 8 8"]) -> F32["batch 10"]:
        return self.features(images)
```

If `nn.Linear(256, 10)` is mistyped as `nn.Linear(128, 10)`, or `forward` declares `-> F32["batch 20"]`, mypy catches the mismatch statically before anything runs.

### Supported stateful PyTorch carriers

- **Linear & parameters:** `nn.Linear` (`(*Ts, In) -> (*Ts, Out)`, `.weight`, `.bias` respecting `bias=False`), `nn.Parameter` (preserves shape and dtype of its tensor).
- **Embeddings & normalization:** `nn.Embedding` (validates `int32`/`int64` indices, `(*Ts) -> (*Ts, EmbDim)`, `.weight`), `nn.LayerNorm` (int or tuple `normalized_shape`), `nn.BatchNorm1d`/`2d`/`3d`, `nn.GroupNorm` (checks `num_channels % num_groups == 0`).
- **Spatial & pooling:** `nn.Conv1d`/`2d`/`3d` (channel, rank, `groups`, `padding="same"`, `.weight`/`.bias`, and symbolic spatial algebra like `height-2`), `nn.MaxPool1d`/`2d`, `nn.AvgPool1d`/`2d`, `nn.AdaptiveAvgPool2d`.
- **Shape & composition:** `nn.Flatten(start_dim, end_dim)`, `nn.Softmax(dim=...)`, `nn.LogSoftmax(dim=...)`, and `nn.Sequential(...)` (chains arbitrary child carriers and activations).

Constructor arguments that are dynamic `int`s (such as `nn.Linear(cfg.d, cfg.h)`) degrade silently to `int` axes without false errors.

## Polymorphic layers with `Generic` (PyTorch, NumPy, JAX)

For reusable blocks parameterized by dimension sizes, use standard `Generic[...]` (or PEP 695 `class Block[D: int, H: int]`):

```python
from typing import Generic, TypeVar
import numpy as np
from numty import F64, batch

I = TypeVar("I", bound=int)
O = TypeVar("O", bound=int)


class Linear(Generic[I, O]):
    def __init__(self, in_features: I, out_features: O) -> None:
        self.w = np.zeros((in_features, out_features))
        self.b = np.zeros((out_features,))

    def __call__(self, x: F64[batch, I]) -> F64[batch, O]:
        return x @ self.w + self.b
```

- **Derived arithmetic dims work across attributes and methods:** a `Generic[I, O]` layer that stores `self.p = np.pad(w, 1)` (`I+2, O+2`) substitutes class arguments into both attribute reads (`layer.p`) and method signatures (`def forward(self, x: F64[batch, "I+2"]) -> F64[batch, "O+2"]`).
- **Scope-leak protection:** storing a method-scoped dim on `self.w` in a non-generic class does not silently unify `inp@__call__` with `inp@__init__` — numty flags the scope leak with `[numty-annotation]` and suggests `Generic[...]`.
- **Per-instance unknown isolation:** data-dependent `?U` dims stored on `self` stay isolated per instance (`a.sel + a.sel` passes; `a.sel + b.sel` is flagged as `[numty-names]`).

## Backward shape inference on stateful modules

`numty_infer` scans `ClassDef.__init__` for `self.<attr> = nn.<Layer>(...)` assignments (`Linear`, `Embedding`, `LayerNorm`, `BatchNorm*`, `GroupNorm`, `Flatten`, `Softmax`, `Sequential`, spatial-preserving `Conv*`, and activations) and lowers `self.<attr>(x)` directly into backward shape constraints. An unannotated `nn.Module` can infer its full `forward` signature straight from `__init__` — even with zero call sites — and `--verify` checks the body against the live carriers.

## Boundaries

- **Dynamic constructor sizes** (`nn.Linear(cfg.hidden, cfg.out)`) keep unknown `int` sizes and stay quiet.
- **`nn.ModuleList` / variable-depth loops** stay rank- and dtype-checked only; use `nn.Sequential(...)` or a fixed tuple when depth is static.
- **Post-`__init__` state mutations** (e.g. scikit-learn `fit()` setting `self.coef_` read by `predict()`) are not tracked as typestate.

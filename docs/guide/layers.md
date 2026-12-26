# Stateful layers and models

numty checks shapes across layer construction, stored weights, and forward calls — turning checking from function-level to model-level across PyTorch, MLX, NumPy, and JAX.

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

## MLX `mlx.nn.Module` (channels last)

MLX's layers are typed the same way: with the plugin, `nn.Conv2d(1, 16, 3, padding=1)` is a `numty.mlx.Conv2d` carrying its channels and its kernel, stride, padding, dilation and groups, and a call answers by MLX's rules. MLX puts channels last, so a conv, a pool and a norm read the last axis: `(batch, height, width, channels)`, where PyTorch reads axis 1. A model's `__call__` with a `numty.mlx` head on its input is checked through its layers:

```python
import mlx.core as mx
import mlx.nn as nn

from numty.mlx import F32


class CNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.norm = nn.LayerNorm(16)
        self.head = nn.Linear(16 * 14 * 14, 10)

    def __call__(self, x: F32["batch 28 28 1"]) -> F32["batch 10"]:
        h = self.norm(self.features(x))  # (batch, 14, 14, 16)
        return self.head(h.reshape(x.shape[0], -1))


images = mx.zeros((8, 28, 28, 1))
logits = CNN()(images)
CNN().features(mx.zeros((8, 1, 28, 28)))  # channels first
nn.MultiHeadAttention(64, 6)
```

```text
doc_cnn.py:21: error: Conv2d expects last dimension 1, got 28 (shape (8, 1, 28, 28))  [numty-shape]
doc_cnn.py:22: error: MultiHeadAttention dims 64 is not a multiple of num_heads 6  [numty-shape]
```

Inside `__call__`, `h` is `(batch, 14, 14, 16)` and the answer `(batch, 10)`, matching the annotation. A `__call__` whose input is a bare `mx.array` gets no shape through its layers.

### Supported MLX carriers

- **Linear & embeddings:** `nn.Linear` (`(*Ts, input_dims) -> (*Ts, output_dims)`), `nn.Embedding` (integer positions, `(*Ts) -> (*Ts, dims)` float32).
- **Normalization:** `nn.LayerNorm`, `nn.RMSNorm`, `nn.GroupNorm`, `nn.BatchNorm`, each checking the last axis.
- **Spatial & pooling:** `nn.Conv1d`/`2d`/`3d` (channel axis, rank, and each spatial size from literal kernel, stride, padding and dilation), `nn.MaxPool1d`/`2d`/`3d`, `nn.AvgPool1d`/`2d`/`3d`.
- **Sequence:** `nn.RNN`, `nn.GRU`, `nn.LSTM` (`(..., length, input_size) -> (..., length, hidden_size)`, the LSTM a pair of hidden and cell states), `nn.MultiHeadAttention(dims, num_heads)` (each input's last axis is `dims`, the answer shaped as the queries; `dims` not a multiple of `num_heads` is reported).
- **Same shape & composition:** the activations (`nn.ReLU()`, `nn.relu`, ...), `nn.Dropout`/`2d`/`3d`, and `nn.Sequential(...)`, which runs each child's call in turn.
- **Parameters:** `.weight`, `.bias` and the other parameters of each of these are float32 arrays of MLX's shapes: a conv's weight is `(out_channels, *kernel, in_channels // groups)`, a recurrent layer's weights stack its gates (`GRU`'s `Wx` is `(3 * hidden_size, input_size)`).

Every call above is held to MLX's own answer by an oracle test that runs it with MLX 0.32.5.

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

- **Derived arithmetic dims work across attributes and methods:** a `Generic[I, O]` layer that stores `self.p = np.pad(w, 1)` (`I+2, O+2`) substitutes class arguments into both attribute reads (`layer.p`) and method signatures (`def forward(self, x: F64[batch, "I+2"]) -> F64[batch, "O+2"]`). The class argument can be a formula of the caller: with `x: F64[N]` and `class Data(Generic[N])`, `Data(x[1:]).x` is `(N-1,)`. A size name of the class or of a method is not the caller's name of the same spelling (`tests/fixtures/class_size_names_ok.py`). The same holds for a method with no array in its signature (`-> "Mat['N-1', K]"`), an operator method, a method of a base class written with a formula, a class with a `*Ts`, and a field that is a function. An attribute of a union of two objects is the union of the two types (`tests/fixtures/class_formula_members_ok.py`).
- **An argument of a size the object gives:** in `def pad(self, w: F64["N-1"] | None = None)` the `N-1` is a size of the object. An argument of another size is an `[arg-type]` error. An argument of unknown size is accepted.
- **Fields of a named tuple or a typed dict:** for `class Row(NamedTuple, Generic[N])` with `b: F64["N-1"]`, `r.b` of an `r: Row[K]` is `(K-1,)`. An unpack (`a, b = r`), `r[1]`, a class pattern and the item `t["b"]` of a typed dict give an unknown size, because mypy reads them with no plugin hook (`tests/fixtures/tuple_field_sizes_ok.py`).
- **Scope-leak protection:** storing a method-scoped dim on `self.w` in a non-generic class does not silently unify `inp@__call__` with `inp@__init__` — numty flags the scope leak with `[numty-annotation]` and suggests `Generic[...]`.
- **Per-instance unknown isolation:** data-dependent `?U` dims stored on `self` stay isolated per instance (`a.sel + a.sel` passes; `a.sel + b.sel` is flagged as `[numty-names]`). Two attributes of one object may have one size, so `a.x + a.y` with `self.x = x[self.keep]` and `self.y = y[self.keep]` is silent (`tests/fixtures/attribute_selections.py`). An attribute that the class sets more than once (`self.sel = self.sel[self.sel > 1]` in another method, `self.i = np.where(m)[0]` or `self.a, self.b = x[m], y[m]` in two of them) has the size `int`, and so has the axis of size 0 of a buffer that grows (`self.rows = np.zeros((0, 3))`, then `np.vstack([self.rows, row])`).

## Backward shape inference on stateful modules

`numty_infer` scans `ClassDef.__init__` for `self.<attr> = nn.<Layer>(...)` assignments (`Linear`, `Embedding`, `LayerNorm`, `BatchNorm*`, `GroupNorm`, `Flatten`, `Softmax`, `Sequential`, spatial-preserving `Conv*`, and activations) and lowers `self.<attr>(x)` directly into backward shape constraints. An unannotated `nn.Module` can infer its full `forward` signature straight from `__init__` — even with zero call sites — and `--verify` checks the body against the live carriers.

An `mlx.nn.Module` is read the same way, its `__call__` in place of `forward`, by MLX's argument names (`input_dims`, `dims`) and channels last: `Linear`, `Embedding` (int32 positions), the four norms, a same-size `Conv*`, the activations and dropouts, `nn.relu` and the other `mlx.nn` functions, and `Sequential` of them. A class `MLP(nn.Module)` with `self.fc1 = nn.Linear(784, 128)` and `self.fc2 = nn.Linear(128, 10)` gets `def __call__(self, x: F32["b 784"]) -> F32["b 10"]`.

## Boundaries

- **Dynamic constructor sizes** (`nn.Linear(cfg.hidden, cfg.out)`) keep unknown `int` sizes and stay quiet.
- **A layer that is replaced** in the same file (`self.fc` bound to two layers in the branches of an `if`, or `model.fc = nn.Linear(4, 2)` below the class) is a plain `nn.Linear`: calls through it are not checked. The same holds for layers put in one list or dict in several places, and for an `nn.Sequential` that is empty or that the file changes (`append`, `insert`, `extend`, `pop`, `add_module`, `net[0] = ...`, `del net[0]`, `+=`, MLX's `net.layers.append(...)`). A layer of the same name in a class that `model` is not of keeps its sizes. Where the file does not show the class of `model` (a parameter with no type, an item of a list), it can be any class of the file. A change in another file is not seen, and neither is one through another name (`new_head(net)`, or `other = net; other.append(...)`). A layer keeps its sizes where the other value makes the same layer (`nn.Linear(4, n)` in both branches; a `device`, a dropout rate or an `eps` may differ), gives the layer back (`model = model.to(device)`, `net = net.half()`) or is `None`. It also keeps them where only `bias` or `dtype` differs, and what differs is then unknown. A subclass counts too: `self.fc = nn.Linear(...)` of other sizes in a subclass makes `self.fc` of the base class plain. An `nn.Parameter` that is replaced in this way has an unknown shape, unless both come from the same sizes (`torch.zeros(4)` and `torch.ones(4)`).
- **A layer that is cast in place** (`emb.half()`, `lin.to(torch.float64)`) in the same file keeps its sizes and has an unknown dtype. A cast of the module that holds it (`model.half()`) is not seen: a layer of `model` keeps the dtype it was made with.
- **One of several layers** (`for fc in (self.fc1, self.fc2): x = fc(x)`): a mismatch is reported when no layer takes the input. When some layers take it, the answer has no shape.
- **`nn.ModuleList` / variable-depth loops** stay rank- and dtype-checked only; use `nn.Sequential(...)` or a fixed tuple when depth is static.
- **Post-`__init__` state mutations** (e.g. scikit-learn `fit()` setting `self.coef_` read by `predict()`) are not tracked as typestate.

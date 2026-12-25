# PyTorch: `torch`

numty checks `torch` code with the solvers it runs on NumPy code. There is nothing to configure beyond the plugin: a file that imports `torch` is checked by torch's rules, a file that imports `numpy` by NumPy's, and a file that imports both gets each call answered by its own library.

```sh
pip install "numty[torch] @ git+https://github.com/sofeikov/numty" mypy
```

The `torch` extra installs PyTorch. The plugin itself does not import it.

## Plain torch, no annotations

```python title="train.py"
import torch

images = torch.randn(64, 28, 28)
weights = torch.zeros(10, 784)  # transposed: should be (784, 10)
bias = torch.zeros(10)

flat = images.view(64, -1)
logits = flat @ weights + bias

scores = torch.zeros(64, 10)
exp = scores.exp()
probs = exp / exp.sum(dim=1)  # forgot keepdim=True
both = torch.cat([scores, torch.zeros(64, 12)])  # joined along the wrong axis
```

```text
train.py:8: error: matmul inner dimensions disagree: 784 vs 10  [numty-shape]
train.py:12: error: true_divide shapes disagree: broadcast shapes disagree at trailing axis 0: 10 vs 64 (shapes (64, 10) vs (64,))  [numty-broadcast]
train.py:13: error: cat dimension 1 differs: 10 vs 12 (shapes (64, 10) vs (64, 12))  [numty-shape]
```

torch's own stubs type every tensor as `torch.Tensor`, with no shape and no dtype, so mypy alone reports nothing here.

## The type: `numty.torch.Tensor`

`torch.Tensor` takes no type parameters, so it cannot hold a shape. With the plugin on, a torch call returns `numty.torch.Tensor[shape, dtype]` instead: a subclass of `torch.Tensor` that exists only for the type checker and holds the same two parameters `numpy.ndarray` does.

```python
x = torch.zeros(2, 3)
reveal_type(x)            # numty.torch.Tensor[tuple[Literal[2], Literal[3]], numpy.dtype[numpy.floating[_32Bit]]]
reveal_type(x.T)          # (3, 2)
reveal_type(x.sum())      # numty.torch.Tensor[tuple[()], ...]: a tensor of no axes
reveal_type(x.argmax(1))  # (2,), int64
```

The dtype is named as NumPy names it (`numpy.dtype[numpy.float32]` for `torch.float32`). NumPy is only the vocabulary: no tensor is turned into an array.

It is a `torch.Tensor` to every signature that asks for one. At runtime nothing changes: the tensors are torch's own, and `isinstance(x, numty.torch.Tensor)` is true for any tensor.

## Annotating functions

`numty.torch` has the heads of `numty`, with the same spelling. They expand to `numty.torch.Tensor` in place of `numpy.ndarray`:

```python
import torch
import torch.nn.functional as F
from numty.torch import F32


def predict(
    w: F32["features classes"], b: F32["1 classes"], x: F32["batch features"],
) -> F32["batch classes"]:
    return F.softmax(x @ w + b, dim=-1)


w = torch.randn(784, 10)                        # (784, 10), float32
b = torch.zeros(1, 10)
images = torch.ones(32, 28, 28)

probs = predict(w, b, images.view(32, -1))      # (32, 10), float32
predict(w.T, b, images.view(32, -1))            # transposed weights
probs / probs.sum(dim=1)                        # forgot keepdim=True
```

```text
model.py:17: error: call-site shape conflict for 'features': 10 (argument 'w', axis 0) vs 784 (argument 'x', axis 1)  [numty-callsite]
model.py:17: error: call-site shape conflict for 'classes': 784 (argument 'w', axis 1) vs 10 (argument 'b', axis 1)  [numty-callsite]
model.py:18: error: true_divide shapes disagree: broadcast shapes disagree at trailing axis 0: 10 vs 32 (shapes (32, 10) vs (32,))  [numty-broadcast]
```

The heads are `F32`, `F16`, `F64`, `I64`, `I32`, `I16`, `I8`, `U8`, `Bool`, `C64`, `C128`, the family heads `Floating` and `Integer`, and the generic `Arr[dtype, ...]`. Everything in [Annotating shapes](annotations.md) applies: string dims, the ready-made names (`batch`, `features`, ...), integers, `F32[()]` for a tensor of no axes, `*Ts` for any rank. Named sizes do the same algebra: in a function that takes `x: F32["batch time"]`, `torch.cat([x, x], dim=1)` is `(batch, 2*time)` and `x[:, 1:] - x` is an error. `isinstance(x, F32)` is true at runtime for a tensor of that dtype.

### `nn.Module`

torch's stubs type `model(x)` as `Any`: `nn.Module.__call__` takes anything. A module's call runs its `forward`, so numty checks `model(x)` against the `forward` of the class and gives it the type `forward` declares:

```python
import torch
from torch import nn
from numty.torch import F32


class Classifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.hidden = nn.Linear(784, 128)
        self.out = nn.Linear(128, 10)

    def forward(self, images: F32["batch 28 28"]) -> F32["batch 10"]:
        flat = images.flatten(1)                # (batch, 784)
        return self.out(torch.relu(self.hidden(flat)))


model = Classifier()
logits = model(torch.ones(64, 28, 28))          # (64, 10), float32
labels = logits.argmax(dim=1)                   # (64,), int64
correct = labels == torch.zeros(32, dtype=torch.long)   # targets of another batch
model(torch.ones(64, 3, 28, 28))                # a channel axis the model does not take
```

```text
model.py:20: error: broadcast shapes disagree at trailing axis 0: 64 vs 32 (shapes (64,) vs (32,))  [numty-broadcast]
model.py:21: error: Argument 1 to "forward" of "Classifier" has incompatible type "Tensor[tuple[Literal[64], Literal[3], Literal[28], Literal[28]], dtype[floating[_32Bit]]]"; expected "Tensor[tuple[Never, Literal[28], Literal[28]], dtype[floating[_32Bit]]]"  [arg-type]
model.py:21: note: "forward" of "Classifier" declares parameter "images" with shape (batch, 28, 28); the argument has shape (64, 3, 28, 28) (rank 4, not 3)
```

`Classifier` holds `nn.Linear(784, 128)` and `nn.Linear(128, 10)`, which numty tracks through generic carriers (`numty.torch.Linear`), so `self.hidden(flat)` is `(batch, 128)`, `self.out(...)` is `(batch, 10)`, a mistyped hidden size like `nn.Linear(64, 10)` fails statically, and `forward`'s body is checked against its declared return type. The activation modules (`nn.ReLU`, `nn.GELU`, `nn.Sigmoid`, `nn.Dropout`, ...) preserve input shape and dtype. See [Stateful layers and models](layers.md) for the full list including `nn.Conv2d`, `nn.Embedding`, `nn.LayerNorm`, `nn.BatchNorm*`, `nn.Sequential`, and `nn.Parameter`.

To infer `numty.torch` heads automatically on an existing PyTorch codebase (including `nn.Module.forward` and `--refine` on bare `torch.Tensor`), see [Inferring annotations](infer.md) and [Inferring a whole repo](../examples/infer-repo.md).

### Code that already says `torch.Tensor`

In a file that imports torch, the annotation `torch.Tensor` is read as `numty.torch.Tensor[Any, Any]`: a tensor of which nothing is known. So a function declared `-> torch.Tensor` can pass its result to one declared `x: F32["n d"]`, and the other way round, with no error. A torch call numty has no solver for returns the same type, as an unsolved NumPy call returns `ndarray[Any, Any]`. A function of torch given as a value, such as `torch.tanh` where `Callable[[Tensor], Tensor]` is declared, returns such a tensor too. `nn.Parameter` in an annotation is read in the same way, as `numty.torch.Parameter[Any, Any]`.

## torch's rules, not NumPy's

The rules come from [shaperules](https://sofeikov.github.io/shaperules/), which answers for torch under NumPy's rule names. Where the two libraries differ, numty follows the one the call belongs to:

| | NumPy | torch |
| --- | --- | --- |
| `zeros` of `(2, 3)` | float64 | float32 |
| `arange(6)` | the platform's int | int64 |
| `x.sum()` | a scalar, `np.float64` | a tensor of no axes |
| `arange(6) / 2` | float64 | float32 |
| `int64 + float16` | float64 | float16 |
| a float32 array with a float64 one of no axes | float64 | float32 |
| `squeeze` of an axis of size 3 | `[numty-shape]`: the axis is not of size 1 | accepted: the shape is unchanged |
| `x[::-1]` | the rows reversed | `[numty-axis]`: torch refuses a negative step |
| `argmax`, `argsort`, `nonzero` | the platform's int | int64 |

A tensor of no axes widens the result only into a higher kind: an int tensor with a float one of no axes is float, and a float32 tensor with a float64 one of no axes stays float32. A Python number does the same: `torch.arange(6) + 1.5` is float32.

### torch's names

torch spells most calls otherwise than NumPy, and numty reads them as written: `view`, `permute`, `unsqueeze`, `expand`, `cat`, `repeat`, `clamp`, `dim=` and `keepdim=`, and the shape given as one sequence or as several ints (`x.view(2, 3)`, `torch.zeros(2, 3)`). A -1 of `expand` keeps the axis, one of a plain `int` size too, and a dtype can be another tensor's (`dtype=y.dtype`). A message names the torch call: `x.view(5, -1)` of six elements is `view cannot infer -1: total size 6 is not divisible by 5`, and `torch.cat` of mismatched tensors is `cat dimension 1 differs`.

## What is solved

Each name below is solved by the hook of the NumPy function of the same meaning, run with torch's rules. A name torch has as a function and as a method is solved as both.

- **Constructors:** `zeros`, `ones`, `empty`, `full` and their `_like` forms, `rand`, `randn`, `rand_like`, `randn_like`, `randint`, `randperm`, `eye`, `arange`, `linspace`, `tensor`, `as_tensor`, `from_numpy`, and `x.new_zeros`, `new_ones`, `new_empty`, `new_full`.
- **Shape:** `reshape`, `view`, `flatten`, `ravel`, `permute`, `transpose`, `t`, `swapaxes`, `swapdims`, `moveaxis`, `movedim`, `squeeze`, `unsqueeze`, `expand`, `broadcast_to`, `repeat`, `tile`, `repeat_interleave`, `flip`, `fliplr`, `flipud`, `roll`, `rot90`, `reshape_as`, `view_as`, `expand_as`.
- **Joins and splits:** `cat`, `concat`, `concatenate`, `stack`, `vstack`, `hstack`, `dstack`, `column_stack`, `unbind`, and iterating or unpacking a tensor (`for row in x`, `a, b = x`).
- **Products:** `@`, `matmul`, `mm`, `bmm`, `mv`, `dot`, `inner`, `outer`, `ger`, `kron`, `tensordot`, `einsum`.
- **Reductions:** `sum`, `prod`, `mean`, `std`, `var`, `amax`, `amin`, `max` and `min` (over every element, or along `dim` with `.values` and `.indices`), `all`, `any`, `argmax`, `argmin`, `argsort`, `sort`, `topk`, `cumsum`, `cumprod`, `nansum`, `nanmean`, `count_nonzero`, `diff`.
- **Elementwise:** the arithmetic, comparison, logical and bitwise operators and their function forms (`add`, `sub`, `mul`, `div`, `pow`, `eq`, `lt`, `logical_and`, ...), the in-place ones (`x += 1`, `x.add_(1)`), the maths functions (`exp`, `log`, `sqrt`, `rsqrt`, `sin`, `tanh`, `erf`, `abs`, `floor`, ...), `maximum`, `minimum`, `where`, `clamp`, `clip`, `round`.
- **Indexing and search:** `x[...]` with integers, slices, `None`, `...`, masks and index tensors, `nonzero`, `argwhere`, `take_along_dim`, `diag`, `diagonal`, `tril`, `triu`.
- **Casts and copies:** `x.float()`, `double`, `half`, `long`, `int`, `short`, `char`, `byte`, `bool`, `cfloat`, `cdouble`, `to(dtype)`, `type_as`; `clone`, `detach`, `contiguous`, `cpu`, `cuda`, `nan_to_num` keep the shape and dtype; `masked_fill` keeps the dtype and has the shape of the tensor and the mask broadcast together; `x.numpy()` is an `ndarray` of the same shape and dtype.
- **Attributes:** `shape`, `size()`, `size(i)`, `dim()`, `ndim`, `numel()`, `T`, `mT`.
- **`torch.nn.functional`:** `relu`, `relu6`, `elu`, `selu`, `celu`, `gelu`, `silu`, `mish`, `leaky_relu`, `rrelu`, `hardtanh`, `hardswish`, `hardsigmoid`, `hardshrink`, `softshrink`, `tanhshrink`, `threshold`, `softplus`, `softsign`, `logsigmoid`, `sigmoid`, `softmax`, `log_softmax`, `softmin`, `dropout`, `alpha_dropout` return a float tensor with the shape and dtype it had (`softmax`, `log_softmax` and `softmin` called with `dtype=` return that dtype); `one_hot(x, num_classes)` adds a last axis.
- **`torch.nn` modules:** `Linear`, `Embedding`, `LayerNorm`, `BatchNorm1d`/`2d`/`3d`, `GroupNorm`, `Conv1d`/`2d`/`3d`, `MaxPool1d`/`2d`, `AvgPool1d`/`2d`, `AdaptiveAvgPool2d`, `Flatten`, `Softmax`, `LogSoftmax`, `Sequential`, `Parameter`, plus the activation and dropout modules (`ReLU`, `GELU`, `SiLU`, `Sigmoid`, `Tanh`, `Dropout`, `Identity`, ...); and your own `nn.Module`, through its `forward`. See [Stateful layers and models](layers.md).

## What stays unknown

Anything not listed returns `numty.torch.Tensor[Any, Any]` or the type of torch's stubs, and nothing is reported about it:

- Layers not yet modeled with carriers: `nn.MultiheadAttention`, `nn.RNN`/`LSTM`/`GRU`, `nn.ConvTranspose*`, and dynamic `nn.ModuleList` loops. Their outputs stay `numty.torch.Tensor[Any, Any]`; declare the shape on `forward` where needed.
- `torch.linalg`, `torch.fft`, `F.conv2d`, `F.linear`, the losses (`F.cross_entropy`, `nn.MSELoss`), `torch.split`, `chunk`, `median`, `mode`, `kthvalue`, `cummax`, `cummin`.
- In-place reshapes (`x.squeeze_()`, `x.unsqueeze_(0)`, `x.t_()`, `x.resize_(...)`): the result is unknown, and the variable keeps the type it had before the call.
- A product (`@`, `matmul`, `einsum`, `tensordot`) of tensors of two dtypes, which torch refuses, and `argmax` of a bool or complex tensor: no type and no report.
- `torch.set_default_dtype` is not read: a float made with no dtype is float32.
- `device`, `requires_grad` and autograd are not modelled: `x.grad` is the stubs' `Tensor | None`, and tensors on two devices are not told apart.
- Whether the device has a kernel for an element type is not checked. `bool @ bool` raises `NotImplementedError` on the CPU and has a shape all the same.

## Held against torch

`tests/torch_differential.py` type-checks torch expressions with numty and evaluates the same text with torch. A run fails when numty claims a shape or dtype torch does not produce, gives a concrete type to an expression torch rejects, or reports an error on an expression torch accepts. The expressions are the NumPy oracle's, each rewritten as the torch call of the same meaning, and a fixed list of the calls only torch has. See [Checked against numpy](../internals/checked-against-numpy.md#and-against-pytorch).

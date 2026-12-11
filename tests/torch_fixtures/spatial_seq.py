"""Spatial & composite `torch.nn` carriers: Conv1d/2d/3d, Pool, Sequential (#562)."""
import torch
from torch import nn

from numty.torch import F32

# 1. Conv1d / Conv2d / Conv3d
c1 = nn.Conv1d(3, 8, 3)
reveal_type(c1(torch.zeros(2, 3, 10)))
reveal_type(c1(torch.zeros(3, 10)))
c1(torch.zeros(2, 4, 10))    # bad channels
c1(torch.zeros(2, 3, 2))     # kernel > input

c2 = nn.Conv2d(3, 8, 3, stride=2, padding=1)
reveal_type(c2(torch.zeros(2, 3, 8, 8)))
reveal_type(c2.weight)
reveal_type(c2.bias)
c2_nb = nn.Conv2d(3, 8, 3, bias=False)
reveal_type(c2_nb.bias)
c2_same = nn.Conv2d(3, 8, 3, padding="same")
reveal_type(c2_same(torch.zeros(2, 3, 8, 8)))
nn.Conv2d(5, 12, 3, groups=2)                     # 5 not divisible by 2
nn.Conv2d(3, 8, 3, stride=2, padding="same")      # same with stride > 1

c3 = nn.Conv3d(3, 8, 3)
reveal_type(c3(torch.zeros(1, 3, 5, 6, 7)))


# Symbolic spatial dims through Conv2d & MaxPool2d
def sym_conv(x: F32["batch 3 height width"]) -> None:
    same = nn.Conv2d(3, 8, 3, padding=1)
    shrink = nn.Conv2d(3, 8, 3)
    pool = nn.MaxPool2d(2)
    reveal_type(same(x))
    reveal_type(shrink(x))
    reveal_type(pool(same(x)))


# 2. MaxPool / AvgPool / AdaptiveAvgPool2d
mp1 = nn.MaxPool1d(2)
reveal_type(mp1(torch.zeros(2, 3, 8)))
mp2 = nn.MaxPool2d(2)
reveal_type(mp2(torch.zeros(2, 3, 8, 9)))
mp2_ceil = nn.MaxPool2d(2, ceil_mode=True)
reveal_type(mp2_ceil(torch.zeros(2, 3, 9, 9)))
ap2 = nn.AvgPool2d(2)
reveal_type(ap2(torch.zeros(2, 3, 8, 8)))
aap = nn.AdaptiveAvgPool2d((4, 5))
reveal_type(aap(torch.zeros(2, 8, 7, 7)))
aap_none = nn.AdaptiveAvgPool2d((None, 5))
reveal_type(aap_none(torch.zeros(2, 8, 7, 7)))

# 3. Sequential: full CNN pipeline + interior bug catch
cnn = nn.Sequential(
    nn.Conv2d(3, 16, 3, padding=1),
    nn.BatchNorm2d(16),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(256, 10),
)
reveal_type(cnn(torch.zeros(4, 3, 8, 8)))

bad_seq = nn.Sequential(
    nn.Linear(784, 128),
    nn.ReLU(),
    nn.Linear(64, 10),  # bug: 128 != 64
)
bad_seq(torch.zeros(4, 784))

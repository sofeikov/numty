"""Stateful `torch.nn` carriers: Embedding, LayerNorm, BatchNorm*, GroupNorm, Flatten, Softmax (#561)."""
import torch
from torch import nn

from numty.torch import F32, I64

# 1. Embedding
emb = nn.Embedding(100, 32)
reveal_type(emb(torch.zeros(4, 16, dtype=torch.long)))
reveal_type(emb(torch.tensor(3)))
reveal_type(emb.weight)
emb(torch.zeros(4, 16))  # float indices rejected

# 2. LayerNorm (int and tuple normalized_shape)
ln = nn.LayerNorm(32)
reveal_type(ln(torch.zeros(4, 16, 32)))
reveal_type(ln.weight)
ln(torch.zeros(4, 16, 64))  # trailing dim mismatch

ln2 = nn.LayerNorm((8, 32))
reveal_type(ln2(torch.zeros(4, 8, 32)))
ln2(torch.zeros(32))  # rank too low

# 3. BatchNorm1d / 2d / 3d & GroupNorm
bn1 = nn.BatchNorm1d(16)
reveal_type(bn1(torch.zeros(4, 16)))
reveal_type(bn1(torch.zeros(4, 16, 10)))
reveal_type(bn1.weight)
bn1(torch.zeros(16))        # wrong rank (1D)
bn1(torch.zeros(4, 8))      # wrong channels

bn2 = nn.BatchNorm2d(3)
reveal_type(bn2(torch.zeros(2, 3, 8, 8)))
bn2(torch.zeros(2, 3, 8))   # wrong rank (3D)

bn3 = nn.BatchNorm3d(3)
reveal_type(bn3(torch.zeros(2, 3, 4, 8, 8)))

gn = nn.GroupNorm(2, 6)
reveal_type(gn(torch.zeros(4, 6, 8, 8)))
gn(torch.zeros(4, 8, 8, 8))  # wrong channels
nn.GroupNorm(4, 6)           # 6 not divisible by 4

# 4. Flatten
fl = nn.Flatten()
reveal_type(fl(torch.zeros(4, 3, 8, 8)))
fl(torch.zeros(5))           # start_dim=1 out of range for 1D
fl0 = nn.Flatten(0, 1)
reveal_type(fl0(torch.zeros(2, 3, 4)))

# 5. Softmax & LogSoftmax
sm = nn.Softmax(dim=-1)
reveal_type(sm(torch.zeros(4, 10)))
nn.Softmax(dim=2)(torch.zeros(4, 10))  # dim out of range

lsm = nn.LogSoftmax(dim=1)
reveal_type(lsm(torch.zeros(4, 10)))


# 6. Composed Transformer-like head
class TokenHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(1000, 64)
        self.norm = nn.LayerNorm(64)
        self.proj = nn.Linear(64, 10)
        self.probs = nn.Softmax(dim=-1)

    def forward(self, ids: I64["batch seq"]) -> F32["batch seq 10"]:
        return self.probs(self.proj(self.norm(self.emb(ids))))


head = TokenHead()
reveal_type(head(torch.zeros(8, 12, dtype=torch.long)))

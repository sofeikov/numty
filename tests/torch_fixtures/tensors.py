"""torch calls, each answered by torch's rules."""
import torch
import torch.nn.functional as F
from torch import nn

x = torch.zeros(2, 3)
y = torch.ones((3, 4), dtype=torch.float64)
n = torch.arange(6)

reveal_type(x)
reveal_type(n)
reveal_type(x @ torch.ones(3, 4))
reveal_type(x + 1)
reveal_type(x.reshape(6))
reveal_type(x.view(3, -1))
reveal_type(x.sum(dim=0))
reveal_type(x.sum())
reveal_type(n.reshape(2, 3))
reveal_type(x.flatten())
reveal_type(x.mean(dim=1, keepdim=True))
reveal_type(x.T @ x)
reveal_type(x.shape)
reveal_type(x.size(1))
reveal_type(x.permute(1, 0))
reveal_type(x.unsqueeze(0))
reveal_type(x.unsqueeze(0).squeeze(0))
reveal_type(torch.cat([x, x]))
reveal_type(torch.stack([x, x], dim=1))
reveal_type(n.float())
reveal_type(x.long())
reveal_type(x > 0)
reveal_type(torch.where(x > 0, x, 0.0))
reveal_type(F.relu(x))
reveal_type(x.softmax(dim=-1))
reveal_type(x.argmax(dim=1))
reveal_type(x.max(dim=1).values)
reveal_type(x.max(dim=1).indices)
reveal_type(x.topk(2).values)
reveal_type(x.expand(4, -1, -1))
reveal_type(x.repeat(2, 2))
reveal_type(torch.einsum("ij,kj->ik", x, x))
reveal_type(x[0])
reveal_type(x[:, 1:])
reveal_type(x[None])
reveal_type(x.double() @ y)
reveal_type(n / 2)
reveal_type(n + 1.5)
reveal_type(x + torch.tensor(2.0, dtype=torch.float64))
reveal_type(torch.randint(0, 10, (4,)))
reveal_type(F.one_hot(n, num_classes=6))
reveal_type(x.new_zeros(5))
reveal_type(x.numpy())
reveal_type(x.dim())
reveal_type(x[x > 0])
reveal_type(nn.ReLU()(x))
reveal_type(nn.Linear(3, 4)(x))
x += 1
reveal_type(x)
a, b = x.unbind()
reveal_type(a)


def stubs_only(t: torch.Tensor) -> torch.Tensor:
    return t


reveal_type(stubs_only(x))

x @ x
x + torch.ones(4)
x.reshape(4, 2)
x.view(5, -1)
torch.cat([x, y])
x.sum(dim=2)
x.permute(0, 1, 2)
torch.einsum("ij,ij->i", x, x.T)
x[:, 5]
x[::-1]
x.flatten(2)
torch.stack([x, x.T])
x.squeeze(1).unsqueeze(4)
for row in x:
    reveal_type(row)
p, q, r = x

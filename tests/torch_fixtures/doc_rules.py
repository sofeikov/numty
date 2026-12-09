import numpy as np
import torch

x = torch.zeros(2, 3)
reveal_type(torch.zeros(2, 3))
reveal_type(torch.arange(6))
reveal_type(x.sum())
reveal_type(torch.arange(6) / 2)
reveal_type(torch.ones(3, dtype=torch.int64) + torch.ones(3, dtype=torch.float16))
reveal_type(x + torch.tensor(2.0, dtype=torch.float64))
reveal_type(x.squeeze(1))
reveal_type(x.expand(4, -1, -1))
reveal_type(x.sum(dim=(0, 1)))
x[::-1]

a = np.zeros((2, 3))
reveal_type(np.zeros((2, 3)))
reveal_type(np.arange(6))
reveal_type(a.sum())
reveal_type(np.arange(6) / 2)
reveal_type(np.ones(3, dtype=np.int64) + np.ones(3, dtype=np.float16))
reveal_type(a + np.float64(2.0))
np.squeeze(a, axis=1)
reveal_type(a[::-1])

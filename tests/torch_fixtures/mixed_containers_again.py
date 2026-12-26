"""A second batch of tensors of several dtypes, and other containers than a list and a dict."""
from collections import OrderedDict, deque

import torch

data = [{"x": torch.zeros(2, 5), "y": torch.zeros(2, dtype=torch.int64)}]
data.append({"x": torch.zeros(3, 5), "y": torch.zeros(3, dtype=torch.int64)})
batch = {"x": torch.zeros(2, 5), "y": torch.zeros(2, dtype=torch.int64)}
if len(data) > 1:
    batch = {"x": torch.zeros(6, 5)[:4], "y": torch.zeros(4) > 0}
pair = [torch.zeros(2), torch.zeros(2, dtype=torch.int64)]
pair = [torch.zeros(3) + 1, torch.zeros(3, dtype=torch.int64)]
queue = deque([torch.zeros(2, 5), torch.zeros(2, dtype=torch.int64)])
queue.append(torch.ones(4, 4))
queue.extendleft([torch.ones(1)])
ordered = OrderedDict(batch)
mask = torch.ones(3)
ordered["mask"] = mask
values = list(batch.values())
values.append(mask)
print(len(data), batch["x"].shape, pair[0].shape, len(queue), sorted(ordered), len(values))


def refused() -> None:
    queue.append("a")
    more = {"x": torch.zeros(2, 5), "y": torch.zeros(2, dtype=torch.int64)}
    more = {"x": torch.zeros(4, 5), "y": 1}
    same = [torch.zeros(3), torch.ones(3)]
    same = [torch.zeros(3, 1), torch.ones(3)]
    print(more, same)

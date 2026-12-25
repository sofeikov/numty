"""A tensor put in a list or a dict whose first tensors have several dtypes or ranks."""
import torch

batch = {"x": torch.zeros(2, 5), "y": torch.zeros(2, dtype=torch.int64)}
batch["mask"] = torch.ones(2, 7)
batch.update({"w": torch.ones(1)})
batch.setdefault("k", torch.ones(3))
batch |= {"v": torch.ones(1, 1)}
kinds = [torch.zeros(3), torch.zeros(3, dtype=torch.int64)]
kinds.append(torch.zeros(4))
kinds.extend([torch.zeros(1, 2)])
kinds += [torch.zeros(4, 4)]
kinds[0] = torch.zeros(6)
ranks = [torch.zeros(3), torch.zeros(3, 4)]
ranks.insert(0, torch.zeros(5))
print(sorted(batch), len(kinds), len(ranks))


def refused() -> None:
    batch["n"] = 3
    kinds.append("a")
    same = [torch.zeros(3), torch.ones(3)]
    same.append(torch.zeros(4))

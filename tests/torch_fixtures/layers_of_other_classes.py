"""Layers with one name in several classes, where only the layer of one class is replaced or changed."""
import copy

import torch
from torch import nn

from numty.torch import F32


class Teacher(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(20, 1000)
        self.net = nn.Sequential(nn.Linear(4, 6))
        self.enc = nn.Linear(20, 20)


class Student(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(30, 10)
        self.net = nn.Sequential(nn.Linear(4, 6))
        self.enc = nn.Linear(20, 20)
        self.head = nn.Linear(30, 10)

    def forward(self, x: F32["b 20"]) -> F32["b 10"]:
        self.net(x)  # E: numty-shape
        self.enc(x) + x[:, :3]  # E: numty-broadcast
        self.head(x)  # E: numty-shape
        return self.fc(x)  # E: numty-shape


class Norm(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(30))

    def forward(self, x: F32["b 20"]) -> F32["b 20"]:
        return x * self.weight  # E: numty-broadcast


class Decoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(100, 20)
        self.head = nn.Linear(20, 100)
        self.last = nn.Linear(20, 100)
        self.sub = Teacher()

    def reset(self) -> None:
        self.sub.fc = nn.Linear(20, 9)


class Tuned(Decoder):
    pass


class Trainer:
    def __init__(self, model: Decoder) -> None:
        self.model = model
        self.model.last = nn.Linear(20, 2)


def tie(lm: Decoder) -> None:
    lm.head.weight = lm.emb.weight


def scaled(conv: nn.Conv2d, scale: float) -> nn.Conv2d:
    out = nn.Conv2d(3, 3, 1)
    out.weight = nn.Parameter(conv.weight * scale)
    return out


def adapted(t: Teacher) -> Teacher:
    t.fc = nn.Linear(20, 7)
    t.net[0] = nn.Linear(20, 9)
    t.net.append(nn.Linear(9, 7))
    t.enc.double()
    return t


def loaded(n: int) -> None:
    model = torch.hub.load("pytorch/vision", "resnet18")
    model.head = nn.Linear(n, 5)


teacher = adapted(Teacher())
print((teacher.fc(torch.zeros(3, 20)) - teacher.net(torch.zeros(3, 20))).shape)
again = copy.deepcopy(teacher).eval()
again.fc = nn.Linear(20, 3)
print((again.fc(torch.zeros(3, 20)) - torch.zeros(3, 3)).shape)
trainer = Trainer(Tuned())
trainer.model.sub.fc = nn.Linear(20, 2)
print((trainer.model.sub.fc(torch.zeros(3, 20)) - trainer.model.last(torch.zeros(3, 20))).shape)


def refused(student: Student) -> None:
    student.fc(torch.zeros(3, 20))  # E: numty-shape


class Item(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.out = nn.Linear(20, 10)


items = [Item(), Item()]
for item in items:  # the file does not say what an item is
    item.out = nn.Linear(20, 4)
items[0].out = nn.Linear(20, 4)
print((items[0].out(torch.zeros(3, 20)) - items[1].out(torch.zeros(3, 20)) - torch.zeros(3, 4)).shape)

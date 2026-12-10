"""Python numbers torch refuses for their value (`numty-value`), and the ones it takes."""
import torch

u = torch.zeros(3, dtype=torch.int8)
i = torch.zeros(3, dtype=torch.int64)
h = torch.zeros(3, dtype=torch.float16)
b = torch.zeros(3, dtype=torch.bool)


def wraps() -> object:
    return u + 1000  # torch wraps an int that fits int64


def overflow() -> object:
    return u + 2**64  # E: OverflowError


def reflected() -> object:
    return 2**64 + u  # E: OverflowError


def power() -> object:
    return u ** 128  # E: RuntimeError, refused by the value


def float_power() -> object:
    return h ** 1e300  # E: RuntimeError


def negative_power() -> object:
    return i ** -1  # E: RuntimeError


def function() -> object:
    return torch.pow(u, 128)  # E: RuntimeError


def inplace() -> object:
    global u
    u += 2**64  # E: OverflowError
    return u


def squared() -> object:
    reveal_type(b ** 2)  # int64, not NumPy's int8
    return None


if __name__ == "__main__":
    outcomes = []
    for call in (wraps, overflow, reflected, power, float_power, negative_power, function, inplace):
        try:
            call()
        except Exception as exc:
            outcomes.append(type(exc).__name__)
        else:
            outcomes.append("ok")
    print(" ".join(outcomes))
    print((b ** 2).dtype)

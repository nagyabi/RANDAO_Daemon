from typing import Sequence
import numpy as np
import torch

from utils import SLOTS_PER_EPOCH


def epoch_string(alpha: float) -> str:
    return "".join(["A" if ch == 1 else "H" for ch in np.random.binomial(1, alpha, SLOTS_PER_EPOCH)])

def epoch_string_parallel(N: int, alpha: float, device):
    return torch.bernoulli(torch.full((N, SLOTS_PER_EPOCH), alpha, device=device, dtype=torch.float32))

def cut_to_attack_string(two_epoch: str, size_postfix: int, size_prefix: int) -> str:
    epoch_e, epoch_e_plus = two_epoch.split(".")
    return f"{epoch_e[-size_postfix:]}.{epoch_e_plus[:size_prefix]}"


def all_known(before: str, printer: str, slot: int, slot_0: int) -> set[str]:
    result: set[str] = set()

    rest = before[slot - slot_0 :]  # SLOTS_PER_EPOCH - slot_0 - slot + slot_0 = SLOTS_PER_EPOCH - slot
    l_rest = len(before) - len(printer)

    fr = slot - slot_0 - len(printer)
    # l_rest - fr = len(before) - slot + slot_0 = SLOTS_PER_EPOCH - slot
    assert fr >= 0
    for cfg in range(1 << l_rest):
        print_rest = bin(cfg)[2:].rjust(l_rest, "0").replace("1", "C").replace("0", "N")
        if all(pr == "N" or ch == "A" for pr, ch in zip(print_rest[fr:], rest)):
            result.add(printer + print_rest)
    return result


def means(arr: np.ndarray) -> np.ndarray:
    N = arr.size

    # prefix sums
    prefix_sum = np.zeros(N + 1, dtype=float)
    prefix_sum[1:] = np.cumsum(arr)

    prefix_sq_sum = np.zeros(N + 1, dtype=float)
    prefix_sq_sum[1:] = np.cumsum(arr**2)

    # construct all intervals i:j via broadcasting
    i = np.arange(N + 1)[:, None]  # column vector
    j = np.arange(N + 1)[None, :]  # row vector

    length = j - i
    sum_ = prefix_sum[j] - prefix_sum[i]
    sum_sq = prefix_sq_sum[j] - prefix_sq_sum[i]

    # formula: sum((x - mean)^2) = sum(x^2) - (sum(x)^2)/len
    with np.errstate(invalid="ignore", divide="ignore"):
        result = sum_sq - (sum_**2) / length

    result[length <= 0] = 0
    return result


def optimal_slicing(arr: np.ndarray, slices: int):
    precomp = means(arr)
    N = arr.size
    rewards = precomp[0, :]
    best_slices = [0] * (N + 1)

    iteration_to_best_slices = {0: best_slices}

    for ite in range(1, slices):
        new_rewards = [0] * (N + 1)
        new_best_slices = [0] * (N + 1)

        def eval_slice(i: int, j: int) -> float:
            return rewards[i] + precomp[i, j]

        for idx in range(N + 1):
            lower, upper = 0, idx
            while lower + 1 < upper:
                mid = (upper + lower) // 2
                diff = eval_slice(mid + 1, idx) - eval_slice(mid, idx)
                if diff > 0:
                    upper = mid
                elif diff < 0:
                    lower = mid
                else:
                    lower = upper = mid
            if lower + 1 == upper:
                if eval_slice(lower, idx) < eval_slice(upper, idx):
                    val = lower
                else:
                    val = upper
            else:  # upper == lower
                val = lower

            new_best_slices[idx] = val
            new_rewards[idx] = eval_slice(val, idx)

        best_slices = new_best_slices
        rewards = new_rewards
        iteration_to_best_slices[ite] = best_slices
    sl = N
    result: list[int] = []
    for ite in range(slices - 1, -1, -1):

        sl = iteration_to_best_slices[ite][sl]
        result.append(sl)
    return result


if __name__ == "__main__":
    sl = optimal_slicing(np.array([1, 2, 4, 4.5, 9, 10]), 2)
    print(sl)

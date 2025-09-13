import numpy as np


def epoch_string(alpha: float) -> str:
    return "".join(["A" if ch == 1 else "H" for ch in np.random.binomial(1, alpha, 32)])


def cut_to_attack_string(two_epoch: str, size_postfix: int, size_prefix: int) -> str:
    epoch_e, epoch_e_plus = two_epoch.split(".")
    return f"{epoch_e[-size_postfix:]}.{epoch_e_plus[:size_prefix]}"


def all_known(before: str, printer: int, slot: int, slot_0: int) -> set[str]:
    result: set[str] = set()

    rest = before[slot - slot_0 :]
    l_rest = len(before) - len(printer)

    fr = slot - slot_0 - len(printer)
    assert fr >= 0
    for cfg in range(1 << l_rest):
        print_rest = bin(cfg)[2:].rjust(l_rest, "0").replace("1", "C").replace("0", "N")
        if all(pr == "N" or ch == "A" for pr, ch in zip(print_rest[fr:], rest)):
            result.add(printer + print_rest)
    return result

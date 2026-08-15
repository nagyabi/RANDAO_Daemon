from typing import cast

import pytest

from tree.tree import cut_printer, delete_single_choices, generate_tree, simplify_trees, union_tree
from tree.utils import BaseNode
from utils import SLOTS_PER_EPOCH

arguments = [
    ("A.H", 0.21),
    ("AA.A", 0.13),
    ("AH.A", 0.19),
    ("AH.A", 0.2001),
    ("AH.A", 0.334),
    ("AH.H", 0.333),
    ("AH.H", 0.334),
    ("AHA.H", 0.199),
    ("AHA.A", 0.199),
    ("AHA.H", 0.2001),
    ("AHA.A", 0.2001),
    ("AAHA.H", 0.149),
    ("AAHA.H", 0.163),
    ("AAHA.H", 0.201),
    ("AHHA.H", 0.401),
    ("AHHA.H", 0.39),
    ("AHHA.H", 0.341),
    ("AHHA.H", 0.331),
    ("AAAHHHHHA.A", 0.441),
    ("AH.H", 0.401),
    ("AHAAHA.H", 0.2001),
    ("AHH.A", 0.331),
    ("AHH.A", 0.341),
    ("AHH.A", 0.401),
    ("AHAAHA.H", 0.401),
    ("AHA.H", 0.401),
    ("AAHA.H", 0.401),
    ("AAAAHA.H", 0.11),
    ("AAAHAAAAH.A", 0.4301),
    ("AHHHA.H", 0.498),
    ("AH.A", [0.201, 0.19999]),
    ("AH.A", [0.19999, 0.201]),
    ("AHAAH.A", 0.43),
    ("AAAAAAAAAAAAA.H", 0.09),
    ("AAAAAAAH.A", 0.09),
    ("AHHHHA.A", 0.499),
    ("AHH.A", 0.39),
    ("AHH.A", 0.321),
    (
        "AAAAHHHAAAAHHHA.H",
        [
            0.297856,
            0.302144,
            0.304256,
            0.300768,
            0.296512,
            0.29904,
            0.301216,
            0.298912,
            0.29792,
            0.301376,
            0.304,
            0.298208,
            0.298112,
            0.301248,
            0.298816,
        ],
    ),
    (
        "AAAAHAH.H",
        [0.299776, 0.301088, 0.300064, 0.302944, 0.29664, 0.302496, 0.299648],
    ),
    ("AAAAHHH.A", [0.301248, 0.298976, 0.297696, 0.30144, 0.301472, 0.298848, 0.3]),
    (
        "AAHAAAH.A",
        [0.246784, 0.250304, 0.251968, 0.248224, 0.251456, 0.250688, 0.248928],
    ),
    ("AAAH.A", [0.248224, 0.251456, 0.250688, 0.248928]),
    ("AAH.A", [0.251456, 0.250688, 0.248928]),
    (
        "AHAAAHHHHAHHHA.H",
        [
            0.399136,
            0.401696,
            0.398336,
            0.395136,
            0.398208,
            0.396384,
            0.399776,
            0.393216,
            0.40656,
            0.40128,
            0.40368,
            0.399552,
            0.397984,
            0.396832,
        ],
    ),
]

def rec_printers(tree: BaseNode) -> set[str]:
    cache: dict[int, set[str]] = {}
    
    def helper(tree: BaseNode) -> set[str]:
        if id(tree) in cache:
            return cache[id(tree)]
        if not tree.links:
            return {""}
        result: set[str] = set()
        for link in tree.links:
            rec = helper(link.node)
            result.update([link.printer + el for el in rec])
        
        cache[id(tree)] = result
        return result
    
    return helper(tree)

@pytest.mark.parametrize("attack_string, alpha", arguments)
def test_recursive_generate_tree(attack_string: str, alpha: float | list[float]):
    if isinstance(alpha, float):
        alphas = [alpha] * (len(attack_string) - 2)
    else:
        alphas = alpha
    alphas = cast(list[float], alphas)
    trees = generate_tree(attack_string=attack_string, alphas=alphas, splitting=False)
    union_tree(trees)
    delete_single_choices(trees)
    simplify_trees(trees)
    cut_printer(trees)
    
    before, _ = attack_string.split(".")
    
    for slot, node in trees.items():
        if node is None:
            continue
        
        printers = rec_printers(node)
        assert all([len(printer) == SLOTS_PER_EPOCH - slot for printer in printers])
        act_attack_string = before[len(before) - (SLOTS_PER_EPOCH - slot):]
        assert len(act_attack_string) == SLOTS_PER_EPOCH - slot
        
        for printer in printers:
            prev_noncan_status: str | None = None
            for at, status in zip(act_attack_string, printer):
                if at == "A":
                    prev_noncan_status = None
                else:
                    assert prev_noncan_status is None or prev_noncan_status == status
                    prev_noncan_status = status
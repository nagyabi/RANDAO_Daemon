from typing import cast
from frozendict import frozendict
import pytest

from simulation.action_transformer import ActionTransformer
from tree.tree import generate_tree, union_tree
from tree.utils import ActionSlot, BaseNode, Slot
from simulation.engine import Engine
from utils import SLOTS_PER_EPOCH


same_alpha_non_rec_arguments = [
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
    ("AH.H", 0.401),
    ("AHAAHA.H", 0.2001),
    ("AHH.A", 0.321),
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


@pytest.mark.parametrize("attack_string, alpha", same_alpha_non_rec_arguments)
def test_recursive_generate_tree(attack_string: str, alpha: float | list[float]):
    if isinstance(alpha, float):
        alphas = [alpha] * (len(attack_string) - 2)
    else:
        alphas = alpha
    alphas = cast(list[float], alphas)
    trees = generate_tree(attack_string=attack_string, alphas=alphas, splitting=True)
    union_tree(trees)
    before, after = attack_string.split(".")
    whole = before + after

    # slot_0 = 32 - len(before)
    # slot_end = 31 + len(after)
    for slot_0, tree in trees.items():
        new_before = before[len(before) - max(SLOTS_PER_EPOCH - slot_0, 0) :]
        if tree is None:
            continue
        todos: list[tuple[BaseNode, list[ActionSlot], str]] = [(tree, [], "")]
        to_check: list[tuple[BaseNode, list[ActionSlot], str]] = []
        index = 0
        while index < len(todos):
            node, actions, printer = todos[index]
            if not node.links and todos[index][0].reduced:
                assert node.slot.num not in trees

                to_check.append(todos[index])
            for link in node.links:
                assert all(
                    node.slot <= act.slot <= link.node.slot for act in link.actions
                )
                # if node.slot < link.node.slot:
                #    assert all(node.slot < act.slot for act in link.actions), f"{node.slot=}\n{link.printer=}\n{link.actions}"
                todos.append(
                    (
                        link.node,
                        actions + link.actions,
                        printer + link.printer,
                    )
                )

            index += 1

        for node, actions, printer in to_check:
            if not actions:
                continue
            engine = Engine(
                base_head_slot=slot_0 - 1,
                slot=Slot(slot_0, 0),
                slot_to_alphas=frozendict(
                    {
                        slot: alpha
                        for slot, alpha in enumerate(
                            alphas[len(alphas) - max(SLOTS_PER_EPOCH - slot_0, 0) :], start=slot_0
                        )
                    }
                ),
                slot_to_owner=frozendict(
                    {
                        i: st
                        for i, st in enumerate(
                            new_before + after, start=SLOTS_PER_EPOCH - len(new_before)
                        )
                    }
                ),
                blocks=frozendict({}),
                remaining_votes=frozendict(
                    {
                        slot: alpha
                        for slot, alpha in enumerate(
                            alphas[len(alphas) - max(SLOTS_PER_EPOCH - slot_0, 0) :], start=slot_0
                        )
                    }
                ),
                # stuck=False,
            )
            transformer = ActionTransformer(
                base_slot=slot_0 - 1,
                slot=slot_0,
                alphas=(alphas[len(alphas) - max(SLOTS_PER_EPOCH - slot_0, 0) :]),
                attack_string=new_before + "." + after,
            )

            transformer.append(actions)

            max_slot = max(*[act.slot for act in actions], Slot(SLOTS_PER_EPOCH - 1, 1))

            while engine.slot <= max_slot:
                try:
                    proposed, votes = transformer.progress()
                except Exception as e:
                    raise e

                try:
                    engine = engine.progress(proposed=proposed, votes=votes)
                except Exception as e:
                    raise e
            # assert engine.slot == Slot(slot_0 + len(whole) - 1, phase=0)
            real_heads = engine.head()
            assert len(real_heads) == 1
            head = real_heads[0]
            canonicals: list[int] = []
            while head != engine.base_head_slot:
                canonicals.append(head)
                head = engine.blocks[head].parent_slot

            real_printer = "".join(
                [
                    "C" if slot in canonicals else "N"
                    for slot in range(slot_0, engine.slot.num + 1)
                ]
            )
            assert len(printer) >= SLOTS_PER_EPOCH - slot_0
            assert real_printer.startswith(printer)

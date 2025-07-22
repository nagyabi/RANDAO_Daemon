from frozendict import frozendict
import pytest

from tree.tree import generate_tree
from tree.utils import ActionSlot, ActionType, BaseNode, Slot
from validation.engine import ActionTransformer, Engine, ProposeBlock, Vote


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
]

@pytest.mark.parametrize("attack_string, alpha", same_alpha_non_rec_arguments)
def test_same_alpha_non_recursive_generate_tree(attack_string: str, alpha: float):
    trees = generate_tree(attack_string=attack_string, alphas=[alpha] * (len(attack_string) - 2))
    before, after = attack_string.split(".")
    whole = before + after
    
    # slot_0 = 32 - len(before)
    slot_end = 31 + len(after)
    for slot_0, tree in trees.items():
        new_before = before[len(before) - (32 - slot_0):]
        if tree is None:
            continue
        todos: list[tuple[BaseNode, list[ActionSlot], str]] = [(tree, [], "")]
        to_check: list[tuple[BaseNode, list[ActionSlot], str]] = []
        index = 0
        while index < len(todos):
            node, actions, printer = todos[index]
            if not node.links and todos[index][0].reduced:
                if node.slot.num in trees:
                    assert trees[node.slot.num] is not None
                    todos.append((
                        trees[node.slot.num],
                        actions,
                        printer,
                    ))
                else:
                    to_check.append(todos[index])
            for link in node.links:
                todos.append((
                    link.node,
                    actions + link.actions,
                    printer + link.printer,
                ))
                
            index += 1
        
        for node, actions, printer in to_check:
            if not actions:
                continue
            engine = Engine(
                base_head_slot=slot_0-1,
                slot=Slot(slot_0, 0),
                slot_to_alphas=frozendict({slot: alpha for slot in range(slot_0, max(slot_end, 32))}),
                slot_to_owner=frozendict({i: st for i, st in enumerate(new_before + after, start=32 - len(new_before))}),
                blocks=frozendict({}),
                remaining_votes=frozendict({slot: alpha for slot in range(slot_0, max(slot_end, 32))}),
                stuck=False,
            )
            transformer = ActionTransformer(
                base_slot=slot_0-1,
                slot=slot_0,
                alphas=[alpha] * (slot_end - slot_0),
                attack_string=new_before + "." + after,
            )
            if any(act.action == ActionType.FLUSH for act in actions): # TODO: DELETE
                pass
            transformer.append(actions)
            max_slot = max(*[act.slot for act in actions], Slot(32 - 1, 1))
            while engine.slot <= max_slot:
                try:
                    if any([act.action == ActionType.FORK_STRONG for act in actions]) and actions[0].action == ActionType.PROPOSE:
                        pass
                    curr_actions = transformer.progress()
                except Exception as e:
                    raise e
                proposed = [act for act in curr_actions if isinstance(act, ProposeBlock)]
                votes = [act for act in curr_actions if isinstance(act, Vote)]
                try:
                    engine = engine.progress(proposed=proposed, votes=votes)
                except Exception as e:
                    raise e
            #assert engine.slot == Slot(slot_0 + len(whole) - 1, phase=0)
            real_head = engine.head()
            head = real_head
            canonicals: list[int] = []
            while head != engine.base_head_slot:
                canonicals.append(head)
                head = engine.blocks[head].parent_slot
            
            real_printer = "".join(["C" if slot in canonicals else "N" for slot in range(slot_0, engine.slot.num + 1)])
            if not real_printer.startswith(printer):
                pass
            assert len(printer) >= 32 - slot_0
            assert real_printer.startswith(printer)
            
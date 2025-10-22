from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from typing import Literal, Sequence

import numpy as np

from tree.honest_region import honest_region
from tree.utils import (
    ActionSlot,
    ActionType,
    BaseLink,
    BaseNode,
    ForkingEntry,
    LinkEntry,
    LinkState,
    LongForkEntry,
    NodeState,
    Slot,
    fork_between,
)
from utils import EPSILON, PROPOSER_BOOST


def base_tree(
    attack_string: str, alphas: Sequence[float], previous: dict[int, bool]
) -> BaseNode | None:
    if attack_string[0] == "H":
        return None

    before, after = attack_string.split(".")
    whole = before + after
    slot = 32 - len(before)
    if before.count("H") == 0:
        if before.count("A") == 0:
            return BaseNode(
                slot=Slot(slot, phase=0),
                links=[],
                state=NodeState.JUSTIFIED,
                reduced=False,
            )

        return BaseNode(
            slot=Slot(slot, phase=0),
            links=[
                BaseLink(
                    actions=[ActionSlot(ActionType.PROPOSE, Slot(num=slot, phase=0))],
                    printer="C",
                    node=BaseNode(
                        slot=Slot(slot + 1, phase=0),
                        links=[],
                        state=NodeState.JUSTIFIED,
                        reduced=True,
                    ),
                    state=LinkState.SOLID,
                ),
                BaseLink(
                    actions=[ActionSlot(ActionType.MISS, Slot(num=slot, phase=0))],
                    printer="N",
                    node=BaseNode(
                        slot=Slot(slot + 1, phase=0),
                        links=[],
                        state=NodeState.JUSTIFIED,
                        reduced=True,
                    ),
                    state=LinkState.SOLID,
                ),
            ],
            state=NodeState.JUSTIFIED,
            reduced=False,
        )

    start_and_privpub_to_dest_strong: dict[tuple[int, bool], list[tuple[int, bool]]] = (
        defaultdict(list)
    )

    # possib_starts: list[int] = []
    votes = np.array(alphas)
    # cum_votes = np.cumsum(votes[::-1])[::-1]
    h: int | None = None
    for i, as_state in enumerate(before):
        if as_state == "H":
            break

        # strong only
        after_h = False

        for j in range(i + 1, len(whole)):
            if whole[j] == "H":
                after_h = True
                if h is None:
                    h = j
            elif after_h:
                if not previous.get(slot + j + 1, True):
                    continue
                if sum(votes[i:j]) + PROPOSER_BOOST > j - h - sum(votes[h:j]) + EPSILON:
                    start_and_privpub_to_dest_strong[(slot + i, False)].append(
                        (slot + j + 1, True)
                    )
                if (
                    1 < h
                    and sum(votes[i:j]) + PROPOSER_BOOST
                    > j - h + 1 - sum(votes[h - 1 : j]) + EPSILON
                ):
                    start_and_privpub_to_dest_strong[(slot + i, True)].append(
                        (slot + j + 1, True)
                    )

        # weak only
        after_h = False
        assert h is not None
        for j in range(i + 1, len(before)):
            if before[j] == "H":
                after_h = True
            elif after_h:
                after_h = False  # Next wouldn't be good for weak forking as we do it right after HA
                if not previous[slot + j]:
                    continue
                if sum(votes[i:j]) > j - h - sum(votes[h:j]) + EPSILON:
                    start_and_privpub_to_dest_strong[(slot + i, False)].append(
                        (slot + j, False)
                    )
                if (
                    1 < h
                    and sum(votes[i:j]) > j - h + 1 - sum(votes[h - 1 : j]) + EPSILON
                ):
                    start_and_privpub_to_dest_strong[(slot + i, True)].append(
                        (slot + j, False)
                    )

        if before[-1] == "H":
            if (
                sum(votes[i : len(before)])
                > len(before) - h - sum(votes[h : len(before)]) + EPSILON
            ):
                start_and_privpub_to_dest_strong[(slot + i, False)].append((32, False))
            if (
                1 < h
                and sum(votes[i : len(before)])
                > len(before) - h + 1 - sum(votes[h - 1 : len(before)]) + EPSILON
            ):
                start_and_privpub_to_dest_strong[(slot + i, True)].append((32, False))
    if not start_and_privpub_to_dest_strong:
        return None

    priv_pub_start_to_dest_strong = {
        start: dest_strong
        for (start, pp), dest_strong in start_and_privpub_to_dest_strong.items()
        if pp
    }
    all_plans = [
        bin(i)[2:].rjust(h, "0")[:h].replace("0", "N").replace("1", "C")
        for i in range(1 << h)
    ]
    decisions: list[LinkEntry] = []
    # actions: list[list[ActionSlot]] = []
    # printers: list[str] = []

    # subset_of_releasables_and_fork_print: list[list[tuple[list[int], str]]] = []
    # is_priv_prop: list[bool] = []
    for start, possibs in priv_pub_start_to_dest_strong.items():
        relevant = [
            plan
            for plan in all_plans
            if plan[start - slot] == "C"
            and (
                (("C" + plan[: start - slot])[::-1].index("C") > 0)
                or plan[start - slot + 1 :].count("N") > 0
            )
        ]
        # printers.extend(relevant)

        for printer in relevant:
            ind = -1
            for ind in range(start - slot - 1, -1, -1):
                if printer[ind] == "C":
                    break
            if ind == -1 or printer[ind] == "C":
                st = ind + 1
            else:
                st = ind

            action_before = [
                ActionSlot(
                    action=ActionType.PROPOSE if stat == "C" else ActionType.MISS,
                    slot=Slot(sl, phase=0),
                )
                for sl, stat in enumerate(printer[:st], start=slot)
            ]
            action_after = [
                (
                    ActionSlot(
                        action=ActionType.PRIV_PROPOSE,
                        slot=Slot(sl, phase=0),
                    )
                    if stat == "N"
                    else ActionSlot(
                        action=ActionType.WITHHOLD,
                        slot=Slot(sl, phase=0),
                    )
                )
                for sl, stat in enumerate(printer[st:], start=slot + st)
            ] + [
                ActionSlot(
                    action=ActionType.RELEASE_PRIVPROP,
                    slot=Slot(slot + h - 1, phase=0),
                )
            ]
            fork_entries = [
                ForkingEntry(
                    withheld_blocks=[
                        sl
                        for sl, st in enumerate(printer[st:], start=slot + st)
                        if st == "C"
                    ],
                    fork_printer=printer[st:],
                    destination=dest,
                    is_strong=strong,
                )
                for dest, strong in possibs
            ]
            pub_index = ind
            for pub_index in range(st, len(printer)):
                if printer[pub_index] == "N":
                    break
            assert printer[pub_index] == "N"
            conf_decision = LinkEntry(
                index_of_pub=pub_index,
                pre_actions=action_before,
                actions=action_after,
                pre_printer=printer[:st],
                pub_printer="".join(["C" if i == "N" else "N" for i in printer[st:]]),
                is_confident=True,
                forking_possibilities=fork_entries,
            )
            assert "N" in conf_decision.pub_printer
            decisions.append(conf_decision)

    miss_all = [
        (start, dest, strong)
        for (start, pp), entries in start_and_privpub_to_dest_strong.items()
        if not pp
        for dest, strong in entries
    ]
    miss_dest_strong_to_latest_start: dict[tuple[int, bool], int] = defaultdict(
        lambda: -1
    )
    for start, dest, strong in miss_all:
        miss_dest_strong_to_latest_start[(dest, strong)] = max(
            start, miss_dest_strong_to_latest_start[(dest, strong)]
        )
    miss_start_to_latest_start_dest_strong: dict[int, list[tuple[int, int, bool]]] = (
        defaultdict(list)
    )
    for start, dest, strong in miss_all:
        miss_start_to_latest_start_dest_strong[start].append(
            (
                miss_dest_strong_to_latest_start[(dest, strong)],
                dest,
                strong,
            )
        )

    for start, miss_possibs in miss_start_to_latest_start_dest_strong.items():
        # (latest_start, dest, strong)
        assert 0 < h
        len_free = max(start - slot - 1, 0)
        plans = [
            bin(pl)[2:]
            .rjust(len_free, "0")[:len_free]
            .replace("0", "N")
            .replace("1", "C")
            for pl in range(1 << len_free)
        ]
        if slot < start:
            plans = [pl + "C" for pl in plans]
        plans = [pl + "N" * (h - start + slot) for pl in plans]
        assert all([len(pl) == h for pl in plans])  # TODO: delete
        for plan in plans:
            action_before = [
                ActionSlot(
                    action=ActionType.PROPOSE if st == "C" else ActionType.MISS,
                    slot=Slot(sl, phase=0),
                )
                for sl, st in enumerate(plan[: start - slot], start=slot)
            ]
            action_after = [
                ActionSlot(
                    action=ActionType.WITHHOLD,
                    slot=Slot(sl, phase=0),
                )
                for sl, _ in enumerate(plan[start - slot :], start=start)
            ]
            inner_plans = [
                bin(pl)[2:]
                .rjust(h - start + slot, "0")[: h - start + slot]
                .replace("0", "N")
                .replace("1", "C")
                for pl in range(1 << (h - start + slot))
            ]
            possibilities: list[ForkingEntry] = []
            for inner_plan in inner_plans:
                if "C" not in inner_plan:
                    continue
                act_latest = start + inner_plan.index("C")
                for latest_start, dest, strong in miss_possibs:
                    if act_latest <= latest_start:
                        possibilities.append(
                            ForkingEntry(
                                withheld_blocks=[
                                    sl
                                    for sl, st in enumerate(inner_plan, start=start)
                                    if st == "C"
                                ],
                                fork_printer=inner_plan,  # plan[: start - slot] +
                                destination=dest,
                                is_strong=strong,
                            )
                        )

            assert h is not None
            # from_h = len(plan) - 1 - plan[::-1].index("N")  # if "N" in plan else 0
            decisions.append(
                LinkEntry(
                    index_of_pub=h,
                    pre_actions=action_before,
                    actions=action_after,
                    pre_printer=plan[: start - slot],
                    pub_printer=plan[start - slot :],
                    is_confident=False,
                    forking_possibilities=possibilities,
                )
            )

    if not decisions:
        return None
    # print(f"{decisions=}")
    # action till first honest, printer, withheld_blocks_possib
    adv_starts: list[int] = []
    prev_h = True
    is_weak = before[-1] == "H"

    for sl, st in enumerate(whole[h:], start=slot + h):
        if st == "H":
            prev_h = True
        elif prev_h:
            prev_h = False
            if sl < 32 or not is_weak:
                adv_starts.append(sl)

    if is_weak:
        adv_starts.append(32)
    adv_starts.append(32 * 2)  # making sure the interval is big enough and closed
    # adv_starts = sorted(list(set(adv_starts)))

    # TODO: ONLY THOSE STARTS WHERE ITS AN ATTACK STRING FROM THERE, SO VALID INNER REGRET
    all_dests = sorted(
        list(
            {
                entry.destination
                for decision in decisions
                for entry in decision.forking_possibilities
            }
        )
    )
    all_relevant_starts = sorted(
        list(
            {
                (adv_s, adv_e)
                for dest in all_dests
                for adv_s, adv_e in zip(adv_starts[:-1], adv_starts[1:])
                if adv_s <= dest < adv_e
            }
        ),
        key=lambda x: x[0],
    )
    nofork_slot = all_relevant_starts[0][0]

    starting_node = BaseNode(
        slot=Slot(slot, phase=0),
        links=[
            BaseLink(  # NOFORK
                actions=[
                    ActionSlot(
                        action=ActionType.PROPOSE,
                        slot=Slot(sl, phase=0),
                    )
                    for sl, st in enumerate(
                        attack_string[: nofork_slot - slot], start=slot
                    )
                    if st == "A"
                ],
                printer="C" * (nofork_slot - slot),
                node=BaseNode(
                    slot=Slot(nofork_slot, phase=0),
                    links=[],
                    state=NodeState.JUSTIFIED,
                    reduced=True,
                ),
                state=LinkState.WEAK,
            )
        ],
        state=None,
        reduced=False,
    )

    for decision in decisions:
        assert "N" in decision.pub_printer

        shift_slot = len(decision.pre_printer)

        from_fork = BaseNode(
            slot=Slot(slot + shift_slot, phase=0),
            links=[],
            state=None,
            reduced=False,
        )
        starting_node.links.append(
            BaseLink(
                actions=decision.pre_actions
                + [
                    ActionSlot(
                        action=ActionType.KEEP_VOTES,
                        slot=Slot(slot + shift_slot, phase=0),
                    )
                ],
                printer=decision.pre_printer,
                node=from_fork,
                state=LinkState.SOLID,
            )
        )
        todos = [
            LongForkEntry(
                node=from_fork,
                actions=decision.actions,
                fork_printer="",
                regret_printer="",
                withheld_blocks=(),
            )
        ]

        # for todo in todos:
        #    todo.actions = decision.actions + todo.actions

        adv_start_to_cluster: dict[int, list[ForkingEntry]] = {}
        sort_possibs = sorted(
            decision.forking_possibilities, key=lambda x: x.destination
        )
        ind_of_possib = 0
        for adv_start, adv_start_end in zip(adv_starts[:-1], adv_starts[1:]):
            if previous[adv_start] if adv_start < 32 else True:
                adv_start_to_cluster[adv_start] = []

            while (
                ind_of_possib < len(sort_possibs)
                and adv_start <= sort_possibs[ind_of_possib].destination < adv_start_end
            ):
                adv_start_to_cluster[adv_start].append(sort_possibs[ind_of_possib])
                ind_of_possib += 1

            if sort_possibs[-1].destination < adv_start_end:
                break

        assert ind_of_possib == len(sort_possibs)

        # AAAAHA
        viable_cluster_starts = sorted(list(adv_start_to_cluster))
        # first = True

        assert h is not None

        for adv_prev, adv_start in zip(
            [slot + h] + viable_cluster_starts[:-1], viable_cluster_starts
        ):
            honest_first = adv_start - 1
            while honest_first >= slot and whole[honest_first - slot] == "H":
                honest_first -= 1
            if whole[honest_first - slot] == "A":
                honest_first += 1
            assert whole[honest_first - slot] == "H"

            ind_of_priv = 0
            for ind_of_priv, st in enumerate(decision.pub_printer):
                if st == "N":
                    break

            next_todos: list[LongForkEntry] = []

            for act_latest in todos:
                curr_todos = fork_between(
                    act_latest=act_latest,
                    roi=whole[adv_prev - slot : adv_start - slot],
                    slot_start=adv_prev,
                )

                for todo in curr_todos:
                    hr = honest_region(
                        attack_string=attack_string[shift_slot:],
                        alphas=alphas[shift_slot:],
                        slot=slot + shift_slot,
                        previous=previous,
                        pub_printer=decision.pub_printer
                        + todo.regret_printer[: honest_first - slot - h],  #
                        # + "C" * (adv_start - honest_first), #before[h : honest_first - slot].replace("A", "N").replace("H", "C"),
                        index_of_priv=ind_of_priv,
                        index_of_pub=decision.index_of_pub - shift_slot,
                        first_honest_cluster=h - shift_slot,
                        current_honest_cluster=honest_first - shift_slot - slot,
                        is_confident=decision.is_confident,
                    )
                    act_latest.node.links.append(
                        BaseLink(
                            actions=(
                                decision.actions
                                if adv_start == viable_cluster_starts[0]
                                else []
                            )
                            + todo.actions,
                            printer="",
                            node=hr.first,
                            state=LinkState.SOLID,
                        )
                    )
                    # act_latest = hr.clean_out

                    # regret
                    hr.clean_out.links.append(
                        BaseLink(
                            actions=[
                                ActionSlot(
                                    action=ActionType.FLUSH,
                                    slot=Slot(adv_start - 1, phase=1),
                                ),
                                ActionSlot(
                                    action=ActionType.VOTE_NORMALLY,
                                    slot=Slot(adv_start, phase=0),
                                ),
                            ],
                            printer=decision.pub_printer + todo.regret_printer,
                            node=BaseNode(
                                slot=Slot(adv_start, phase=0),
                                links=[],
                                state=NodeState.JUSTIFIED,
                                reduced=True,
                            ),
                            state=LinkState.WEAK,
                        )
                    )

                    for possibility in adv_start_to_cluster[adv_start]:
                        current_slot = (
                            possibility.destination - 1 - int(possibility.is_strong)
                        )
                        actions = (
                            [
                                ActionSlot(
                                    action=ActionType.MISS,
                                    slot=Slot(sl, phase=0),
                                )
                                for sl in range(
                                    adv_start,
                                    max(adv_start, possibility.destination - 1),
                                )
                            ]
                            + [
                                ActionSlot(
                                    action=ActionType.RELEASE_WITHHELD,
                                    slot=Slot(
                                        current_slot,
                                        phase=1,
                                    ),
                                    reference_slot=sl,
                                )
                                for sl in possibility.withheld_blocks
                                + list(todo.withheld_blocks)
                            ]
                            + [
                                ActionSlot(
                                    action=(
                                        ActionType.VOTE_STRONG
                                        if possibility.is_strong
                                        else ActionType.VOTE_WEAK
                                    ),
                                    slot=Slot(
                                        current_slot,
                                        phase=1,
                                    ),
                                    reference_slot=possibility.withheld_blocks[0],
                                ),
                            ]
                            + (
                                [
                                    ActionSlot(
                                        action=ActionType.FLUSH,
                                        slot=Slot(current_slot, phase=1),
                                    ),
                                    ActionSlot(
                                        action=(ActionType.FORK_STRONG),
                                        slot=Slot(
                                            current_slot + 1,
                                            phase=0,
                                        ),
                                    ),
                                    ActionSlot(
                                        action=ActionType.VOTE_NORMALLY,
                                        slot=Slot(current_slot + 1, phase=0),
                                    ),
                                ]
                                if possibility.is_strong
                                else [
                                    ActionSlot(
                                        action=ActionType.FLUSH,
                                        slot=Slot(current_slot, phase=1),
                                    ),
                                    ActionSlot(
                                        action=ActionType.VOTE_NORMALLY,
                                        slot=Slot(current_slot, phase=1),
                                    ),
                                ]
                            )
                        )
                        after_printer = (
                            "N" * (possibility.destination - adv_start - 1) + "C"
                            if possibility.destination > adv_start
                            else ""
                        )

                        hr.clean_out.links.append(
                            BaseLink(
                                actions=actions,
                                printer=possibility.fork_printer
                                + todo.fork_printer
                                + after_printer,
                                node=BaseNode(
                                    slot=Slot(possibility.destination, phase=0),
                                    links=[],
                                    state=NodeState.JUSTIFIED,
                                    reduced=True,
                                ),
                                state=LinkState.SOLID,
                            )
                        )

                    next_todos.append(
                        LongForkEntry(
                            actions=todo.actions,
                            fork_printer=todo.fork_printer,
                            regret_printer=todo.regret_printer,
                            withheld_blocks=todo.withheld_blocks,
                            node=hr.clean_out,
                        )
                    )

            todos = next_todos
    return starting_node


def generate_tree(
    attack_string: str, alphas: Sequence[float]
) -> dict[int, BaseNode | None]:
    before, after = attack_string.split(".")
    assert len(before) + len(after) - 1 == len(alphas)
    result: dict[int, BaseNode | None] = {}
    for ind in range(1, len(before) + 1):
        result[32 - ind] = base_tree(
            f"{before[-ind:]}.{after}",
            alphas=alphas[len(alphas) - ind - (len(after) - 1) :],
            previous={k: bool(v) for k, v in result.items()},
        )
    return result


def union_tree(trees: dict[int, BaseNode | None]) -> None:
    def rec_link_union(link: BaseLink):
        if link.node.reduced:
            if link.node.slot.num in trees:
                assert trees[link.node.slot.num] is not None
                link.node = trees[link.node.slot.num]
        else:
            rec_node_union(link.node)

    def rec_node_union(node: BaseNode):
        for link in node.links:
            rec_link_union(link)

    for tree in trees.values():
        if tree is None:
            continue
        rec_node_union(tree)


def reset_tree(trees: dict[int, BaseNode | None]) -> None:
    def reset_tree(node: BaseNode):
        node.data = {}
        for link in node.links:
            link.data = {}
            reset_tree(link.node)

    for tree in trees.values():
        if tree is not None:
            reset_tree(tree)


if __name__ == "__main__":
    # n = 10
    attack_string = "AHH.A"
    trees = generate_tree(
        attack_string, alphas=[0.4351] * len(attack_string.split(".")[0])
    )
    trees[min(trees)].print()
    # print({k: bool(v) for k, v in trees.items()})
    # tr = base_tree("A" * n + "HA.", alphas=[0.34] * (n + 2), previous={**{i: True for i in range(30-n, 30)}, **{30: False, 31: True}})
    # tr.print()
    """
    hr = honest_region(
        attack_string="AHH.A",
        alphas=[0.321] * 4,
        slot=29,
        previous={30: False, 31: False},
        pub_printer="N",
        index_of_priv=0,
        index_of_pub=1,
        current_honest_cluster=1,
        is_confident=False,
    )
    
    hr.first.print()
    """

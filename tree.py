from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from typing import Literal, Sequence

import numpy as np

from utils import EPSILON, PROPOSER_BOOST


class ActionType(Enum):
    PROPOSE = "PROPOSE"
    MISS = "MISS"
    WITHHOLD = "WITHHOLD"
    PRIV_PROPOSE = "PRIV_PROPOSE"
    RELEASE_PRIVPROP = "RELEASE_PRIVPROP"
    RELEASE_WITHHELD = "RELEASE_WITHHELD"
    RELEASE_ALL_WITHHELD = "RELEASE_ALL_WITHHELD"
    VOTE_STRONG = "VOTE_STRONG"
    VOTE_WEAK = "VOTE_WEAK"
    FLUSH = "FLUSH"
    VOTE_NORMALLY = "VOTE_NORMALLY"
    KEEP_VOTES = "KEEP_VOTES"


@dataclass(frozen=True)
class Slot:
    num: int
    phase: int


@dataclass
class ActionSlot:
    action: ActionType
    slot: Slot
    reference_slot: int | None = None


class LinkState(Enum):
    SOLID = 1  # solid action
    WEAK = 0  # While noforking or regret are possible actions, these do NOT justify a node.


class NodeState(Enum):
    JUSTIFIED = 1  # reduced or there is a solid link leading to a justified node
    ABORTED = 0


@dataclass
class BaseLink:
    actions: Sequence[ActionSlot]
    printer: Sequence[Literal["C", "N"]]
    node: "BaseNode"
    state: LinkState

    def print(self, intend: str = ""):
        print(f"{intend}Actions:")
        for action in self.actions:
            print(
                f"{intend}  {action.action.value} - ({action.slot.num} - {action.slot.phase})"
            )
            if action.reference_slot is not None:
                print(f"{intend}    --> referring to slot={action.reference_slot}")
        print(f"{intend}Printer='{self.printer}'")
        self.node.print(intend=intend + "  ")


@dataclass
class BaseNode:
    slot: Slot
    links: list[BaseLink]
    state: NodeState | None
    reduced: bool  # whether its reduced to a previous state

    def print(self, intend: str = ""):
        print(f"{intend}STATE")
        print(f"{intend}Slot: {self.slot.num} - {self.slot.phase}")
        print(f"{intend}Links:")
        for link in self.links:
            link.print(intend=intend + "  ")


@dataclass
class HonestRegion:
    first: BaseNode
    clean_out: BaseNode


class VoteChecker:
    def __init__(
        self,
        votes_from_withhold: tuple[float],
        index_of_priv: int,  # head of earliest private branch
        index_of_pub: int,  # head of public branch (not baseline, because we dont fork the baseline)
        current_index: int,
        index_of_pub_start: int | None = None,
        printer: str = "",
        clean: bool = True,
        pub_votes: float | None = None,
        priv_votes: float | None = None,
        remaining_votes: list[float] | None = None,
        stuck: bool = False,
    ):
        self.votes_static = votes_from_withhold
        self.index_of_priv = index_of_priv
        self.index_of_pub = index_of_pub
        self.current_index = current_index
        self.printer = printer
        self.clean = clean
        self.stuck = stuck
        if remaining_votes is None:
            assert index_of_pub_start is not None
            self.remaining_votes = list(votes_from_withhold)
            self.pub_votes = (
                current_index
                + 1
                - index_of_pub_start
                - sum(votes_from_withhold[index_of_pub_start : current_index + 1])
            )
            self.priv_votes = 0.0
        else:
            assert pub_votes is not None and priv_votes is not None
            self.pub_votes = pub_votes
            self.priv_votes = priv_votes
            self.remaining_votes = remaining_votes
        self.head_is_pub = self.pub_votes >= self.priv_votes

    def advance(self) -> "VoteChecker":
        assert not self.stuck
        new_stuck = False
        pub_votes, priv_votes = self.pub_votes, self.priv_votes
        if self.current_index + 1 < len(self.votes_static):
            if self.head_is_pub:
                pub_votes += 1 - self.votes_static[self.current_index + 1]
            else:
                priv_votes += 1 - self.votes_static[self.current_index + 1]
        else:
            new_stuck = True
        return VoteChecker(
            votes_from_withhold=self.votes_static,
            index_of_priv=self.index_of_priv,
            index_of_pub=self.index_of_pub,
            current_index=self.current_index + 1,
            printer=self.printer + "C",
            clean=self.clean,
            pub_votes=pub_votes,
            priv_votes=priv_votes,
            remaining_votes=self.remaining_votes,
            stuck=new_stuck,
        )

    def __switch(self, advantage: float) -> "VoteChecker | None":
        assert not self.stuck
        new_stuck = False
        if self.head_is_pub:
            evil, good = self.pub_votes, self.priv_votes
            ind = self.index_of_priv
        else:
            evil, good = self.priv_votes, self.pub_votes
            ind = self.index_of_pub
        new_remaining_votes = list(self.remaining_votes)
        while good + advantage < evil + EPSILON / 2 and ind <= self.current_index:
            if good + advantage + new_remaining_votes[ind] >= evil + EPSILON:
                diff = evil + EPSILON - good - advantage
                good += diff
                new_remaining_votes[ind] -= diff
            else:
                good += new_remaining_votes[ind]
                new_remaining_votes[ind] = 0.0
                ind += 1
        if ind > self.current_index:
            return None
        if self.current_index + 1 < len(self.remaining_votes):
            good += 1 - self.remaining_votes[self.current_index + 1]
        else:
            new_stuck = True
        
        if self.head_is_pub:
            pub_votes, priv_votes = evil, good
            index_of_priv = ind
            index_of_pub = self.index_of_pub
        else:
            priv_votes, pub_votes = evil, good
            index_of_priv = self.index_of_priv
            index_of_pub = ind
        rev_printer = "".join(["C" if ch == "N" else "N" for ch in self.printer])
        result = VoteChecker(
            votes_from_withhold=self.votes_static,
            index_of_priv=index_of_priv,
            index_of_pub=index_of_pub,
            current_index=self.current_index + 1,
            printer=rev_printer + "C",
            clean=False,
            pub_votes=pub_votes,
            priv_votes=priv_votes,
            remaining_votes=new_remaining_votes,
            stuck=new_stuck,
        )
        assert result.head_is_pub == (not self.head_is_pub)
        return result

    def switch_weak(self) -> "VoteChecker | None":
        return self.__switch(0.0)

    def switch_strong(self) -> "VoteChecker | None":
        return self.__switch(PROPOSER_BOOST)


def honest_region(
    attack_string: str,
    alphas: list[float],
    slot: int,
    previous: dict[int, bool],
    pub_printer: str,
    index_of_priv: int,
    index_of_pub: int,
    first_honest_cluster: int,
    current_honest_cluster: int,
    is_confident: bool,
) -> HonestRegion:
    before, after = attack_string.split(".")
    whole = before + after
    last_h = current_honest_cluster
    for i in range(current_honest_cluster, len(before)):
        if before[i] == "A":
            break
        last_h = i
    assert slot + last_h < 32, f"{slot=} {last_h=}"
    assert slot + last_h == 31 or previous[slot + last_h + 1]
    last_as: list[int] = []
    for i, st in enumerate(
        whole[last_h + 1 :], start=last_h + 1
    ):  # we expect A^nH or ""
        if st == "H":
            break
        last_as.append(i)
    last_as = [a for a in last_as if slot + a + 1 >= 32 or previous[slot + a + 1]]

    def is_viable(case: VoteChecker) -> bool:
        while case.current_index < last_h:
            case = case.advance()
        if case.switch_weak():
            return True
        if last_as:
            while case.current_index < last_as[0] - 1:
                case = case.advance()
            return bool(case.switch_strong())
        return False

    # AAAAHHAAAAHHAAAAHHA.
    base = VoteChecker(
        votes_from_withhold=tuple(alphas),
        index_of_priv=index_of_priv,
        index_of_pub=index_of_pub,
        current_index=current_honest_cluster,
        index_of_pub_start=first_honest_cluster - bool(is_confident),
        printer=pub_printer + "C",
    )

    todos: list[tuple[VoteChecker, BaseLink]] = []
    first_nodes: list[BaseNode] = []
    previous: BaseNode | None = None
    current: BaseNode | None = None

    while base.current_index < last_h:
        switched = base.switch_weak()
        if switched and is_viable(switched):
            out = BaseLink(
                actions=[
                    ActionSlot(
                        action=ActionType.RELEASE_ALL_WITHHELD,
                        slot=Slot(
                            num=slot + base.current_index,
                            phase=1,
                        ),
                    ),
                    ActionSlot(
                        action=ActionType.VOTE_WEAK,
                        slot=Slot(
                            num=slot + base.current_index,
                            phase=1,
                        ),
                        reference_slot=slot
                        + (index_of_priv if base.head_is_pub else index_of_pub),
                    ),
                ],
                printer="",
                node=None,
                state=LinkState.SOLID,
            )
            current = BaseNode(
                slot=Slot(slot + base.current_index, phase=1),
                links=[out],
                state=None,
                reduced=False,
            )
            if previous is not None:
                previous.links.append(
                    BaseLink(
                        actions=[], printer="", node=current, state=LinkState.SOLID
                    )
                )
            previous = current
            todos.append((switched, out))
            first_nodes.append(current)
        base = base.advance()

    current = BaseNode(
        slot=Slot(slot + last_h, phase=1),
        links=[],
        state=None,
        reduced=False,
    )
    if previous is not None:
        previous.links.append(
            BaseLink(actions=[], printer="", node=current, state=LinkState.SOLID)
        )
    first_nodes.append(current)

    result = HonestRegion(first=first_nodes[0], clean_out=first_nodes[-1])

    final_todos: list[tuple[VoteChecker, BaseNode]] = []
    previous = None
    while todos:
        base, link = todos.pop()
        while base.current_index < last_h:
            switched = base.switch_weak()
            if switched and is_viable(switched):
                out = BaseLink(
                    actions=[
                        ActionSlot(
                            action=ActionType.VOTE_WEAK,
                            slot=Slot(
                                num=slot + base.current_index,
                                phase=1,
                            ),
                            reference_slot=slot
                            + (index_of_priv if base.head_is_pub else index_of_pub),
                        )
                    ],
                    printer="",
                    node=None,
                    state=LinkState.SOLID,
                )
                current = BaseNode(
                    slot=Slot(slot + base.current_index, phase=1),
                    links=[out],
                    state=None,
                    reduced=False,
                )
                if previous is not None:
                    previous.links.append(
                        BaseLink(
                            actions=[], printer="", node=current, state=LinkState.SOLID
                        )
                    )
                else:
                    link.node = current
                previous = current
                todos.append((switched, out))
            base = base.advance()
        current = BaseNode(
            slot=Slot(slot + last_h, phase=1),
            links=[],
            state=None,
            reduced=False,
        )
        if previous is not None:
            previous.links.append(
                BaseLink(actions=[], printer="", node=current, state=LinkState.SOLID)
            )
        else:
            link.node = current
        final_todos.append((base, current))

    for checker, final in final_todos:
        final.links.append(
            BaseLink(
                actions=[
                    ActionSlot(
                        action=ActionType.FLUSH,
                        slot=Slot(slot + last_h + 1, phase=0),
                    ),
                    ActionSlot(
                        action=ActionType.VOTE_NORMALLY,
                        slot=Slot(slot + last_h + 1, phase=0),
                    ),
                ],
                printer=checker.printer,
                node=BaseNode(
                    slot=Slot(slot + last_h + 1, phase=0),
                    links=[],
                    state=NodeState.JUSTIFIED,
                    reduced=True,
                ),
                state=LinkState.SOLID,
            )
        )
        switch_weak = checker.switch_weak()
        if switch_weak:
            final.links.append(
                BaseLink(
                    actions=[
                        ActionSlot(
                            action=ActionType.VOTE_WEAK,
                            slot=Slot(slot + last_h, phase=1),
                            reference_slot=slot
                            + (index_of_priv if checker.head_is_pub else index_of_pub),
                        ),
                        ActionSlot(
                            action=ActionType.FLUSH,
                            slot=Slot(slot + switch_weak.current_index, phase=0),
                        ),
                        ActionSlot(
                            action=ActionType.VOTE_NORMALLY,
                            slot=Slot(slot + last_h + 1, phase=0),
                        ),
                    ],
                    printer=switch_weak.printer[:-1],
                    node=BaseNode(
                        slot=Slot(slot + last_h + 1, phase=0),
                        links=[],
                        state=NodeState.JUSTIFIED,
                        reduced=True,
                    ),
                    state=LinkState.SOLID,
                )
            )
        else:
            possible = False
            strong = checker
            for ind in last_as:
                while strong.current_index < ind - 1:
                    strong = strong.advance()
                switch = strong.switch_strong()
                if switch:
                    possible = True
                    final.links.append(
                        BaseLink(
                            actions=[
                                ActionSlot(
                                    action=ActionType.VOTE_STRONG,
                                    slot=Slot(slot + switch.current_index, phase=0),
                                    reference_slot=slot
                                    + (
                                        index_of_priv
                                        if strong.head_is_pub
                                        else index_of_pub
                                    ),
                                ),
                                ActionSlot(
                                    action=ActionType.FLUSH,
                                    slot=Slot(slot + switch.current_index, phase=0),
                                ),
                                ActionSlot(
                                    action=ActionType.VOTE_NORMALLY,
                                    slot=Slot(slot + switch.current_index, phase=0),
                                ),
                            ],
                            printer=switch.printer,
                            node=BaseNode(
                                slot=Slot(slot + switch.current_index + 1, phase=0),
                                links=[],
                                state=NodeState.JUSTIFIED,
                                reduced=True,
                            ),
                            state=LinkState.SOLID,
                        )
                    )
            assert possible

    return result


# @dataclass
# class ForkPossibility:
#    destination: int
#    is_strong: bool


@dataclass
class ForkingEntry:
    withheld_blocks: list[int]
    fork_printer: str
    destination: int
    is_strong: bool


@dataclass
class LinkEntry:
    index_of_pub: int
    actions: list[ActionSlot]
    pre_printer: str
    pub_printer: str
    is_confident: bool
    forking_possibilities: list[ForkingEntry]

@dataclass
class LongForkPossib:
    actions: list[ActionSlot]
    fork_printer: str
    regret_printer: str

@dataclass
class LongForkEntry(LongForkPossib):
    node: BaseNode
    


def fork_between(act_latest: LongForkEntry, roi: str, slot_start: int) -> list[LongForkPossib]:
    res: list[LongForkEntry] = []
    num_of_as = roi.count("A")
    for cfg in range(2 ** num_of_as):
        b_cfg = bin(cfg)[2:].rjust(num_of_as, "0")
        ind_of_A = 0
        actions: list[ActionSlot] = []
        fork_printer: list[str] = []
        regret_printer: list[str] = []
        for sl, st in enumerate(roi, start=slot_start):
            if st == "A":
                actions.append(ActionSlot(
                    action=ActionType.PROPOSE if b_cfg[ind_of_A] == "0" else ActionType.WITHHOLD,
                    slot=Slot(sl, phase=0),
                ))
                
                fork_printer.append("N" if b_cfg[ind_of_A] == "0" else "C")
                regret_printer.append("C" if b_cfg[ind_of_A] == "0" else "N")
                ind_of_A += 1
            else:
                fork_printer.append("N")
                regret_printer.append("C")
            
        res.append(LongForkPossib(
            actions=actions,
            fork_printer=act_latest.fork_printer + "".join(fork_printer),
            regret_printer=act_latest.regret_printer + "".join(regret_printer),
        ))
    return res

def base_tree(
    attack_string: str, alphas: list[float], previous: dict[int, bool]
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
                if 1 < h and sum(votes[i:j]) + PROPOSER_BOOST > j - h + 1 - sum(
                    votes[h - 1 : j]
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
                if 1 < h and sum(votes[i:j]) > j - h + 1 - sum(votes[h - 1 : j]):
                    start_and_privpub_to_dest_strong[(slot + i, True)].append(
                        (slot + j, False)
                    )

        if before[-1] == "H":
            if sum(votes[i : len(before)]) > len(before) - h - sum(
                votes[h : len(before)]
            ):
                start_and_privpub_to_dest_strong[(slot + i, False)].append((32, False))
            if 1 < h and sum(votes[i : len(before)]) > len(before) - h + 1 - sum(
                votes[h - 1 : len(before)]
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
                (
                    ActionSlot(
                        action=ActionType.PROPOSE,
                        slot=Slot(sl, phase=0),
                    )
                    if stat == "C"
                    else ActionSlot(
                        action=ActionType.MISS,
                        slot=Slot(sl, phase=0),
                    )
                )
                for sl, stat in enumerate(printer[:st], start=slot)
            ]
            action_after = [
                (
                    ActionSlot(
                        action=ActionType.PRIV_PROPOSE,
                        slot=Slot(sl, phase=0),
                    )
                    if stat == "C"
                    else ActionSlot(
                        action=ActionType.WITHHOLD,
                        slot=Slot(sl, phase=0),
                    )
                )
                for sl, stat in enumerate(printer[st:], start=start)
            ] + [
                ActionSlot(
                    action=ActionType.RELEASE_PRIVPROP,
                    slot=Slot(h - 1, phase=0),
                )
            ]
            fork_entries = [
                ForkingEntry(
                    withheld_blocks=[
                        sl
                        for sl, st in enumerate(printer[st:], start=start)
                        if st == "N"
                    ],
                    fork_printer=printer,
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
                actions=action_before + action_after,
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
                                fork_printer=plan[: start - slot] + inner_plan,
                                destination=dest,
                                is_strong=strong,
                            )
                        )

            actions = action_before + action_after
            assert h is not None
            from_h = len(plan) - 1 - plan[::-1].index("N")  # if "N" in plan else 0
            decisions.append(
                LinkEntry(
                    index_of_pub=h,
                    actions=actions,
                    pre_printer=plan[:from_h],
                    pub_printer=plan[from_h:],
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
    #adv_starts = sorted(list(set(adv_starts)))

    
    # TODO: ONLY THOSE STARTS WHERE ITS AN ATTACK STRING FROM THERE, SO VALID INNER REGRET
    all_dests = sorted(list({entry.destination for decision in decisions for entry in decision.forking_possibilities}))
    all_relevant_starts = sorted(list({(adv_s, adv_e) for dest in all_dests for adv_s, adv_e in zip(adv_starts[:-1], adv_starts[1:]) if adv_s <= dest < adv_e}), key=lambda x: x[0])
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
                    for sl, st in enumerate(attack_string[:nofork_slot - slot], start=slot)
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
                actions=[
                    ActionSlot(
                        action=ActionType.PROPOSE if st == "C" else ActionType.MISS,
                        slot=Slot(sl, phase=0),
                    )
                    for sl, st in enumerate(decision.pre_printer, start=slot)
                ]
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
        todos = [LongForkEntry(
            node=from_fork,
            actions=decision.actions,
            fork_printer="",
            regret_printer="",
        )]
        
        
        #for todo in todos:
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
        
        
        
        for adv_prev, adv_start in zip([slot + h] + viable_cluster_starts[:-1], viable_cluster_starts):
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
                    roi=whole[adv_prev - slot:adv_start - slot],
                    slot_start=adv_prev,
                )
                
                
                for todo in curr_todos:
                    if before == "AHHA":
                        pass
                    
                    hr = honest_region(
                        attack_string=attack_string[shift_slot:],
                        alphas=alphas[shift_slot:],
                        slot=slot + shift_slot,
                        previous=previous,
                        pub_printer=decision.pub_printer + todo.regret_printer[:honest_first - slot - h], # 
                        #+ "C" * (adv_start - honest_first), #before[h : honest_first - slot].replace("A", "N").replace("H", "C"),
                        index_of_priv=ind_of_priv,
                        index_of_pub=decision.index_of_pub - shift_slot,
                        first_honest_cluster=h - shift_slot,
                        current_honest_cluster=honest_first - shift_slot - slot,
                        is_confident=decision.is_confident,
                    )
                    act_latest.node.links.append(
                        BaseLink(
                            actions=(decision.actions if adv_start == viable_cluster_starts[0] else []) + todo.actions,
                            printer="",
                            node=hr.first,
                            state=LinkState.SOLID,
                        )
                    )
                    #act_latest = hr.clean_out

                    # regret # TODO
                    hr.clean_out.links.append(
                        BaseLink(
                            actions=[
                                ActionSlot(
                                    action=ActionType.FLUSH,
                                    slot=Slot(adv_start, phase=0),
                                )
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
                        actions = [
                            ActionSlot(
                                action=ActionType.MISS,
                                slot=Slot(sl, phase=0),
                            )
                            for sl in range(adv_start, max(adv_start, possibility.destination - 1))
                        ] +[
                            ActionSlot(
                                action=ActionType.RELEASE_WITHHELD,
                                slot=Slot(
                                    possibility.destination - 1 - int(possibility.is_strong),
                                    phase=1,
                                ),
                                reference_slot=sl,
                            )
                            for sl in possibility.withheld_blocks
                        ] + [
                            ActionSlot(
                                action=(
                                    ActionType.VOTE_STRONG
                                    if possibility.is_strong
                                    else ActionType.VOTE_WEAK
                                ),
                                slot=Slot(
                                    possibility.destination - 1 - int(possibility.is_strong),
                                    phase=1,
                                ),
                                reference_slot=possibility.withheld_blocks[0],
                            )
                        ]
                        after_printer = "N" * (possibility.destination - adv_start - 1) + "C" if possibility.destination > adv_start else ""
                        
                        
                        hr.clean_out.links.append(BaseLink(
                            actions=actions,
                            printer=possibility.fork_printer + todo.fork_printer + after_printer,
                            node=BaseNode(
                                slot=Slot(possibility.destination, phase=0),
                                links=[],
                                state=NodeState.JUSTIFIED,
                                reduced=True,
                            ),
                            state=LinkState.SOLID,
                        ))
                        
                        
                        
                    next_todos.append(
                        LongForkEntry(
                            actions=todo.actions,
                            fork_printer=todo.fork_printer,
                            regret_printer=todo.regret_printer,
                            node=hr.clean_out,
                        )
                    )
                        
                    
                
                    
                    
                
                
            todos = next_todos
    return starting_node


def generate_tree(
    attack_string: str, alphas: list[float]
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


if __name__ == "__main__":
    # n = 10
    trees = generate_tree("AHH.A", alphas=[0.4001] * 3)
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

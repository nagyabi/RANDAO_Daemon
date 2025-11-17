from typing import cast
from tree.utils import (
    ActionSlot,
    ActionType,
    BaseLink,
    BaseNode,
    HonestRegion,
    LinkState,
    NodeState,
    Slot,
    VoteInterval,
)
from utils import EPSILON, PROPOSER_BOOST, SLOTS_PER_EPOCH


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
        pub_votes: VoteInterval | None = None,
        priv_votes: VoteInterval | None = None,
        remaining_votes: list[float] | None = None,
    ):
        self.votes_static = votes_from_withhold
        self.index_of_priv = index_of_priv
        self.index_of_pub = index_of_pub
        self.current_index = current_index
        self.printer = printer
        self.clean = clean
        if remaining_votes is None:
            assert index_of_pub_start is not None
            self.remaining_votes = list(votes_from_withhold)
            pub_votes = (
                current_index
                - index_of_pub_start
                - sum(votes_from_withhold[index_of_pub_start:current_index])
            )
            self.pub_votes = VoteInterval(pub_votes, pub_votes)
            self.priv_votes = VoteInterval(0.0, 0.0)
        else:
            assert pub_votes is not None and priv_votes is not None
            self.pub_votes = pub_votes
            self.priv_votes = priv_votes
            self.remaining_votes = remaining_votes
        head_is_pub = self.pub_votes >= self.priv_votes
        assert head_is_pub is not None
        self.head_is_pub = head_is_pub

    def advance(self) -> "VoteChecker":
        pub_votes, priv_votes = self.pub_votes, self.priv_votes

        if self.head_is_pub:
            pub_votes += 1 - self.votes_static[self.current_index]
        else:
            priv_votes += 1 - self.votes_static[self.current_index]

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
        )

    def __switch(self, advantage: float) -> "VoteChecker | None":
        if self.head_is_pub:
            evil, good = self.pub_votes, self.priv_votes
            ind = self.index_of_priv
        else:
            evil, good = self.priv_votes, self.pub_votes
            ind = self.index_of_pub
        new_remaining_votes = list(self.remaining_votes)
        old_evil = evil
        evil += 1 - self.votes_static[self.current_index]
        evil = cast(VoteInterval, evil)  # Pylance failure
        tried = advantage > 0.0

        while (
            not (good + advantage >= evil + EPSILON / 2) and ind <= self.current_index
        ):
            if (
                not tried
                and ind < self.current_index
                and not (good + new_remaining_votes[ind] <= old_evil + PROPOSER_BOOST)
            ):
                tried = True

                prev_diff = old_evil.low + PROPOSER_BOOST - good.up
                assert prev_diff >= 0
                assert new_remaining_votes[ind] >= prev_diff

                diff = max(prev_diff - EPSILON, 0.0)
                necessary = evil.up + EPSILON - good.low - advantage
                assert necessary > 0.0
                if necessary <= diff + new_remaining_votes[self.current_index]:
                    amount = min(diff, necessary)

                    new_remaining_votes[ind] -= amount
                    if necessary - diff > 0:
                        new_remaining_votes[self.current_index] -= necessary - diff
                    good += necessary
                    continue
                else:
                    return None
            if good + advantage + new_remaining_votes[ind] >= evil + EPSILON:
                diff = evil.up + EPSILON - good.low - advantage
                good += diff
                new_remaining_votes[ind] -= diff
            else:
                good += new_remaining_votes[ind]
                new_remaining_votes[ind] = 0.0
                ind += 1
        if ind > self.current_index:
            return None

        # good += 1 - self.votes_static[self.current_index]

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
        )

        # assert result.head_is_pub == (not self.head_is_pub) # May not hold for strong switches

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
    assert slot + last_h < SLOTS_PER_EPOCH, f"{slot=} {last_h=}"
    assert slot + last_h == SLOTS_PER_EPOCH - 1 or previous[slot + last_h + 1]
    last_as: list[int] = []
    for i, st in enumerate(
        whole[last_h + 1 :], start=last_h + 1
    ):  # we expect A^nH or ""
        if st == "H":
            break
        last_as.append(i)
    last_as = [a for a in last_as if slot + a + 1 >= SLOTS_PER_EPOCH or previous[slot + a + 1]]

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

    while todos:
        previous = None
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
                        slot=Slot(slot + last_h, phase=1),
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
                            slot=Slot(slot + last_h, phase=1),
                        ),
                        ActionSlot(
                            action=ActionType.VOTE_NORMALLY,
                            slot=Slot(slot + last_h, phase=1),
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
                    assert switch.current_index == ind  # TODO: DELETE
                    possible = True
                    final.links.append(
                        BaseLink(
                            actions=[
                                ActionSlot(
                                    action=ActionType.VOTE_STRONG,
                                    slot=Slot(slot + ind - 1, phase=1),
                                    reference_slot=slot
                                    + (
                                        index_of_priv
                                        if strong.head_is_pub
                                        else index_of_pub
                                    ),
                                ),
                                ActionSlot(
                                    action=ActionType.FLUSH,
                                    slot=Slot(slot + ind - 1, phase=1),
                                ),
                                ActionSlot(
                                    action=ActionType.FORK_STRONG,
                                    slot=Slot(slot + ind, phase=0),
                                ),
                                ActionSlot(
                                    action=ActionType.VOTE_NORMALLY,
                                    slot=Slot(slot + ind, phase=0),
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

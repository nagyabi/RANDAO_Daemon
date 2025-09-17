from collections import defaultdict
from dataclasses import dataclass
from typing import cast

from frozendict import frozendict

from tree.utils import ActionSlot, Slot, ActionType, VoteInterval
from utils import EPSILON, PROPOSER_BOOST


# --- START OF TRUSTED REGION --- #
@dataclass(frozen=True)
class Block:
    slot: int
    parent_slot: int
    votes: VoteInterval

    on_time: bool


class Action:
    pass


@dataclass(frozen=True)
class Vote(Action):
    from_slot: int
    to_slot: int
    amount: float


@dataclass(frozen=True)
class ProposeBlock(Action):
    block: Block


@dataclass(frozen=True)
class Engine:
    base_head_slot: int
    slot: Slot

    slot_to_alphas: frozendict[int, float]
    slot_to_owner: frozendict[int, str]

    blocks: frozendict[int, Block]
    remaining_votes: frozendict[int, float]

    def head(self) -> list[int]:
        slot_to_acc_votes: dict[int, VoteInterval] = {}
        for slot in sorted(list(self.blocks)):

            slot_to_acc_votes[slot] = self.blocks[slot].votes
            if slot == self.slot.num and self.blocks[slot].on_time:
                slot_to_acc_votes[slot] += PROPOSER_BOOST

            act_slot = self.blocks[slot].parent_slot
            while act_slot != self.base_head_slot:
                slot_to_acc_votes[act_slot] += slot_to_acc_votes[slot]
                act_slot = self.blocks[act_slot].parent_slot

        slot_to_desc: dict[int, list[int]] = defaultdict(list)
        for block in self.blocks.values():
            slot_to_desc[block.parent_slot].append(block.slot)

        heads = [self.base_head_slot]
        head_idx = 0
        while head_idx < len(heads):
            if heads[head_idx] in slot_to_desc:
                votes = [
                    (desc, slot_to_acc_votes[desc])
                    for desc in slot_to_desc[heads[head_idx]]
                ]
                best = max(votes, key=lambda x: x[1].low)
                heads.extend([slot for slot, vote in votes if not (vote < best[1])])
            head_idx += 1

        heads = [head for head in heads if head not in slot_to_desc]
        assert len(heads) >= 1
        return heads

    def progress(self, proposed: list[ProposeBlock], votes: list[Vote]) -> "Engine":
        new_blocks = dict(self.blocks)
        new_remaining_votes = dict(self.remaining_votes)

        if self.slot.phase == 0:
            if self.slot_to_owner[self.slot.num] == "H":
                assert not proposed
                assert not votes
                heads = self.head()
                assert (
                    len(heads) == 1
                ), f"At sphase 0 of honest slot ({self.slot}), the head should be unambigous, instead got {heads}"
                new_blocks[self.slot.num] = Block(
                    slot=self.slot.num,
                    parent_slot=heads[0],
                    votes=VoteInterval(0.0, 0.0),
                    on_time=True,
                )
            else:
                for prop in proposed:
                    assert prop.block.slot not in new_blocks
                    assert not prop.block.on_time or prop.block.slot == self.slot.num
                    assert prop.block.votes == 0.0
                    new_blocks[prop.block.slot] = prop.block

                for vote in votes:
                    assert (
                        vote.from_slot != self.slot.num
                    )  # only previous, not the time for voting
                    assert new_remaining_votes[vote.from_slot] >= vote.amount
                    assert vote.from_slot >= vote.to_slot
                    new_remaining_votes[vote.from_slot] -= vote.amount
        else:
            for prop in proposed:
                assert prop.block.slot not in new_blocks
                assert not prop.block.on_time
                assert prop.block.votes == 0.0
                new_blocks[prop.block.slot] = prop.block
            # adding not same slot votes
            for vote in votes:

                if vote.from_slot != self.slot.num:
                    assert new_remaining_votes[vote.from_slot] >= vote.amount
                    assert vote.from_slot >= vote.to_slot
                    new_remaining_votes[vote.from_slot] -= vote.amount
                    if vote.to_slot != self.base_head_slot:
                        new_blocks[vote.to_slot] = Block(
                            slot=new_blocks[vote.to_slot].slot,
                            parent_slot=new_blocks[vote.to_slot].parent_slot,
                            votes=new_blocks[vote.to_slot].votes + vote.amount,
                            on_time=new_blocks[vote.to_slot].on_time,
                        )
            advance = Engine(
                base_head_slot=self.base_head_slot,
                slot=self.slot,
                slot_to_alphas=self.slot_to_alphas,
                slot_to_owner=self.slot_to_owner,
                blocks=frozendict(new_blocks),
                remaining_votes=frozendict(new_remaining_votes),
            )
            adv_heads = advance.head()
            heads = self.head()
            all_heads = set(heads).union(adv_heads)
            if len(all_heads) == 1:
                head = list(all_heads)[0]
                if head != self.base_head_slot:
                    new_blocks[head] = Block(
                        slot=new_blocks[head].slot,
                        parent_slot=new_blocks[head].parent_slot,
                        votes=new_blocks[head].votes
                        + 1
                        - self.slot_to_alphas[self.slot.num],
                        on_time=new_blocks[head].on_time,
                    )
            else:
                for head in all_heads:
                    if head != self.base_head_slot:
                        new_blocks[head] = Block(
                            slot=new_blocks[head].slot,
                            parent_slot=new_blocks[head].parent_slot,
                            votes=new_blocks[head].votes
                            + VoteInterval(0.0, 1 - self.slot_to_alphas[self.slot.num]),
                            on_time=new_blocks[head].on_time,
                        )
            for vote in votes:
                if vote.from_slot == self.slot.num:
                    assert new_remaining_votes[vote.from_slot] >= vote.amount

                    assert vote.from_slot >= vote.to_slot
                    new_remaining_votes[vote.from_slot] -= vote.amount
                    if vote.to_slot != self.base_head_slot:
                        new_blocks[vote.to_slot] = Block(
                            slot=new_blocks[vote.to_slot].slot,
                            parent_slot=new_blocks[vote.to_slot].parent_slot,
                            votes=new_blocks[vote.to_slot].votes + vote.amount,
                            on_time=new_blocks[vote.to_slot].on_time,
                        )

        return Engine(
            base_head_slot=self.base_head_slot,
            slot=Slot(self.slot.num + self.slot.phase, phase=(self.slot.phase + 1) % 2),
            slot_to_alphas=self.slot_to_alphas,
            slot_to_owner=self.slot_to_owner,
            blocks=frozendict(new_blocks),
            remaining_votes=frozendict(new_remaining_votes),
        )
        # --- EOF TRUSTED REGION --- #

        # watch out for same slot votes not counting

        # H - 0:  NO BLOCKS, NO VOTES


@dataclass
class ActionTransformer:
    def __init__(
        self,
        base_slot: int,
        slot: int,
        alphas: list[float],
        attack_string: str,
    ):
        self.last_consens_block = base_slot
        self.slot_0 = slot
        self.slot = Slot(slot, phase=0)
        self.whole = attack_string.replace(".", "")

        self.head = base_slot
        self.todo_actions: list[ActionSlot] = []
        self.action_index = 0
        self.index = 0

        self.normal = True

        self.alphas = alphas
        self.remaining_votes = list(alphas)

        self.strong_fork_parent: int | None = None

        self.privprop_blocks: list[int] = []

        self.withheld_blocks: list[int] = []

        self.private_branch: list[int] = []
        self.priv_votes = VoteInterval(0.0, 0.0)

        self.public_branch: list[int] = []
        self.pub_votes = VoteInterval(0.0, 0.0)

    def append(self, actions: list[ActionSlot]) -> None:
        self.todo_actions.extend(actions)

        assert all(
            [
                act1.slot <= act2.slot
                for act1, act2 in zip(self.todo_actions[:-1], self.todo_actions[1:])
            ]
        )

    def progress(self) -> tuple[list[ProposeBlock], list[Vote]]:
        self.handled_honest_actions = False
        res_actions: list[Action] = []

        # new_pub_votes = 0.0
        # self.new_priv_votes = 0.0

        if self.slot.phase == 0 and self.whole[self.slot.num - self.slot_0] == "H":
            if self.normal:
                self.last_consens_block = self.slot.num
            elif self.head in [self.last_consens_block] + self.public_branch:
                self.public_branch.append(self.slot.num)
            elif self.head in self.private_branch:
                self.private_branch.append(self.slot.num)
            else:
                raise ValueError
            # assert not (self.action_index < len(self.todo_actions) and self.todo_actions[self.action_index].slot == self.slot)
            self.head = self.slot.num

        if self.normal and self.slot.phase == 1:
            res_actions.append(
                Vote(
                    from_slot=self.slot.num,
                    to_slot=self.head,
                    amount=self.remaining_votes[self.slot.num - self.slot_0],
                )
            )
            assert self.remaining_votes[self.slot.num - self.slot_0] > 0.0
            # new_pub_votes = self.remaining_votes[self.slot.num - self.slot_0]
            self.remaining_votes[self.slot.num - self.slot_0] = 0.0

        while (
            self.action_index < len(self.todo_actions)
            and self.todo_actions[self.action_index].slot == self.slot
        ):

            match self.todo_actions[self.action_index].action:
                case ActionType.PROPOSE:
                    res_actions.extend(
                        self.propose(self.todo_actions[self.action_index])
                    )
                case ActionType.MISS:
                    pass
                case ActionType.WITHHOLD:
                    self.withhold()
                case ActionType.PRIV_PROPOSE:
                    self.priv_propose()
                case ActionType.RELEASE_PRIVPROP:
                    res_actions.extend(self.release_privprop())
                case ActionType.RELEASE_WITHHELD:
                    res_actions.extend(
                        self.release_withheld(self.todo_actions[self.action_index])
                    )
                case ActionType.RELEASE_ALL_WITHHELD:
                    res_actions.extend(self.release_all_withheld())
                case ActionType.VOTE_STRONG:
                    res_actions.extend(
                        self.__vote(
                            self.todo_actions[self.action_index], is_strong=True
                        )
                    )
                case ActionType.FORK_STRONG:
                    res_actions.extend(self.fork_strong())
                case ActionType.VOTE_WEAK:
                    res_actions.extend(
                        self.__vote(
                            self.todo_actions[self.action_index], is_strong=False
                        )
                    )
                case ActionType.FLUSH:
                    res_actions.extend(self.flush())
                case ActionType.VOTE_NORMALLY:
                    self.normal = True
                case ActionType.KEEP_VOTES:
                    self.normal = False
                case _:
                    raise ValueError(
                        f"{self.todo_actions[self.action_index].action} is not recognized"
                    )

            self.action_index += 1

        if self.slot.phase == 1:
            # honest voting for new head
            if not self.handled_honest_actions:
                if self.head in self.public_branch:
                    self.pub_votes += 1 - self.alphas[self.slot.num - self.slot_0]
                elif self.head in self.private_branch:
                    self.priv_votes += 1 - self.alphas[self.slot.num - self.slot_0]
                else:
                    assert not self.public_branch and not self.private_branch

            # if not self.normal:
            #    self.pub_votes += new_pub_votes
            # self.priv_votes += self.new_priv_votes

        self.slot = Slot(
            self.slot.num + self.slot.phase, phase=(self.slot.phase + 1) % 2
        )

        # Summarize votes
        blocks = [act for act in res_actions if isinstance(act, ProposeBlock)]
        blocks = sorted(blocks, key=lambda x: x.block.slot)
        raw_votes = [act for act in res_actions if isinstance(act, Vote)]
        vote_summary: dict[tuple[int, int], float] = defaultdict(float)
        for vote in raw_votes:
            vote_summary[(vote.from_slot, vote.to_slot)] += vote.amount
        votes = [Vote(fr, to, amount) for (fr, to), amount in vote_summary.items()]
        return (blocks, votes)

    def propose(self, action: ActionSlot) -> list[Action]:
        assert self.slot.phase == 0
        prev_head = self.head
        self.head = self.slot.num
        if self.normal:
            self.last_consens_block = self.slot.num
        else:
            self.public_branch.append(self.slot.num)
        return [
            ProposeBlock(
                block=Block(
                    slot=action.slot.num,
                    parent_slot=prev_head,
                    votes=VoteInterval(0.0, 0.0),
                    on_time=True,
                )
            ),
        ]

    def withhold(self) -> None:
        assert not self.normal
        assert self.slot.phase == 0
        self.withheld_blocks.append(self.slot.num)

    def priv_propose(self) -> None:
        assert not self.normal
        assert self.slot.phase == 0
        self.privprop_blocks.append(self.slot.num)

    def release_privprop(self) -> list[Action]:
        assert self.privprop_blocks
        result: list[Action] = []
        for prev_slot, slot in zip(
            [self.head] + self.privprop_blocks[:-1], self.privprop_blocks
        ):
            result.append(
                ProposeBlock(
                    block=Block(
                        slot=slot,
                        parent_slot=prev_slot,
                        votes=VoteInterval(0.0, 0.0),
                        on_time=slot == self.slot.num and self.slot.phase == 0,
                    )
                )
            )

        assert not self.public_branch
        self.head = self.privprop_blocks[-1]
        self.public_branch = self.privprop_blocks
        self.privprop_blocks = []
        # self.pub_votes += 1 - self.alphas[self.slot.num - self.slot_0]
        return result

    def release_withheld(self, action: ActionSlot) -> list[Action]:
        assert self.head not in self.withheld_blocks
        assert action.reference_slot is not None
        assert action.reference_slot in self.withheld_blocks

        # result: list[Action] = []
        # for prev_slot, slot in zip([self.base_slot] + self.withheld_blocks[:-1], self.withheld_blocks):
        result = [
            ProposeBlock(
                block=Block(
                    slot=action.reference_slot,
                    parent_slot=([self.last_consens_block] + self.private_branch)[-1],
                    votes=VoteInterval(0.0, 0.0),
                    on_time=action.reference_slot == self.slot.num
                    and self.slot.phase == 0,
                )
            )
        ]

        self.private_branch.append(action.reference_slot)

        return result

    def release_all_withheld(self) -> list[Action]:
        # assert self.slot.num in self.withheld_blocks
        assert self.withheld_blocks

        result: list[Action] = []
        for prev_slot, slot in zip(
            [self.last_consens_block] + self.withheld_blocks[:-1], self.withheld_blocks
        ):
            assert slot in self.withheld_blocks
            result.append(
                ProposeBlock(
                    block=Block(
                        slot=slot,
                        parent_slot=prev_slot,
                        votes=VoteInterval(0.0, 0.0),
                        on_time=slot == self.slot.num and self.slot.phase == 0,
                    )
                )
            )
            self.private_branch.append(slot)

        return result

    def __vote(self, action: ActionSlot, is_strong: bool) -> list[Action]:
        assert action.reference_slot is not None
        assert self.slot.phase == 1

        evil_votes: VoteInterval
        if action.reference_slot in self.public_branch:
            good_votes = self.pub_votes
            good_branch = self.public_branch
            evil_votes = self.priv_votes

        elif action.reference_slot in self.private_branch:
            good_votes = self.priv_votes
            good_branch = self.private_branch
            evil_votes = self.pub_votes

        else:
            raise ValueError

        old_evil_votes = evil_votes
        evil_votes += 1 - self.alphas[self.slot.num - self.slot_0]
        evil_votes = cast(VoteInterval, evil_votes)

        index = good_branch[0] - self.slot_0
        index_of_blocks = 0

        result: list[Action] = []
        advantage = PROPOSER_BOOST if is_strong else 0.0
        tried = is_strong
        ambigous = False
        while (
            not (good_votes + advantage >= evil_votes + EPSILON / 2)
            and index <= self.slot.num - self.slot_0
        ):
            # Making sure we are voting for the newest block
            while (
                index_of_blocks < len(good_branch) - 1
                and good_branch[index_of_blocks + 1] <= index + self.slot_0
            ):
                index_of_blocks += 1
            if (
                not tried
                and index + self.slot_0 < self.slot.num
                and not (
                    good_votes + self.remaining_votes[index]
                    <= old_evil_votes + PROPOSER_BOOST
                )
            ):
                tried = True
                # prev_diff - self.remaining[votes] == - curr_diff

                prev_diff = old_evil_votes.low + PROPOSER_BOOST - good_votes.up
                assert prev_diff >= 0
                # curr_diff == self.remaining_votes[index] - prev_diff => self.remaining_votes[index] > prev_diff
                curr_diff = (
                    good_votes.up
                    + self.remaining_votes[index]
                    - old_evil_votes.low
                    - PROPOSER_BOOST
                )
                assert curr_diff > 0
                assert self.remaining_votes[index] >= prev_diff
                diff = max(prev_diff - EPSILON, 0.0)
                necessary = evil_votes.up + EPSILON - good_votes.low - advantage
                assert necessary > 0.0
                if (
                    necessary
                    <= diff + self.remaining_votes[self.slot.num - self.slot_0]
                ):
                    amount = min(diff, necessary)
                    if amount > 0:

                        result.append(
                            Vote(
                                from_slot=index + self.slot_0,
                                to_slot=good_branch[index_of_blocks],
                                amount=amount,
                            )
                        )
                        self.remaining_votes[index] -= amount
                    if necessary - diff > 0:
                        while (
                            index_of_blocks < len(good_branch) - 1
                            and good_branch[index_of_blocks + 1] <= index + self.slot_0
                        ):
                            index_of_blocks += 1
                        result.append(
                            Vote(
                                from_slot=self.slot.num,
                                to_slot=good_branch[index_of_blocks],
                                amount=necessary - diff,
                            )
                        )
                        self.remaining_votes[self.slot.num - self.slot_0] -= (
                            necessary - diff
                        )
                    good_votes += necessary
                    continue
                else:
                    ambigous = True

            if (
                good_votes + advantage + self.remaining_votes[index]
                >= evil_votes + EPSILON
            ):
                diff = evil_votes.up + EPSILON - good_votes.low - advantage

                good_votes += diff
                self.remaining_votes[index] -= diff
                if diff > 0:
                    result.append(
                        Vote(
                            from_slot=index + self.slot_0,
                            to_slot=good_branch[index_of_blocks],
                            amount=diff,
                        )
                    )
            else:
                good_votes += self.remaining_votes[index]
                if self.remaining_votes[index] > 0:
                    result.append(
                        Vote(
                            from_slot=index + self.slot_0,
                            to_slot=good_branch[index_of_blocks],
                            amount=self.remaining_votes[index],
                        )
                    )
                self.remaining_votes[index] = 0.0
                index += 1
        assert index <= self.slot.num - self.slot_0
        self.strong_fork_parent = self.head = good_branch[-1]

        if action.reference_slot in self.public_branch:
            self.pub_votes = good_votes
        elif action.reference_slot in self.private_branch:
            self.priv_votes = good_votes

        self.handled_honest_actions = True
        if ambigous:

            self.pub_votes += VoteInterval(
                0.0, 1 - self.alphas[self.slot.num - self.slot_0]
            )
            self.priv_votes += VoteInterval(
                0.0, 1 - self.alphas[self.slot.num - self.slot_0]
            )
        else:
            if action.reference_slot in self.public_branch:
                self.priv_votes = evil_votes
            elif action.reference_slot in self.private_branch:
                self.pub_votes = evil_votes

        return result

    def fork_strong(self) -> list[Action]:
        assert self.strong_fork_parent is not None
        fork_parent = self.strong_fork_parent
        self.head = self.last_consens_block = self.slot.num
        self.strong_fork_parent = None
        return [
            ProposeBlock(
                block=Block(
                    slot=self.slot.num,
                    parent_slot=fork_parent,
                    votes=VoteInterval(0.0, 0.0),
                    on_time=True,
                )
            )
        ]

    def flush(self) -> list[Action]:
        # Voting the remaining votes
        if self.head in self.public_branch:
            branch = self.public_branch
        elif self.head in self.private_branch:
            branch = self.private_branch
        else:
            raise ValueError
        assert branch[-1] == self.head
        branch = [self.last_consens_block] + branch

        index_of_blocks = 0

        assert all(
            vote == 0.0
            for vote in self.remaining_votes[: max(0, branch[0] - self.slot_0)]
        )

        result: list[Action] = []
        for index in range(
            max(0, branch[0] - self.slot_0),
            min(
                self.slot.num + self.slot.phase - self.slot_0, len(self.remaining_votes)
            ),
        ):
            while (
                index_of_blocks < len(branch) - 1
                and branch[index_of_blocks + 1] <= index + self.slot_0
            ):
                index_of_blocks += 1
            if self.remaining_votes[index] > 0:
                result.append(
                    Vote(
                        from_slot=index + self.slot_0,
                        to_slot=branch[index_of_blocks],
                        amount=self.remaining_votes[index],
                    )
                )
                self.remaining_votes[index] = 0.0
        self.last_consens_block = self.head
        self.public_branch = []
        self.withheld_blocks = []
        self.private_branch = []
        self.pub_votes = VoteInterval(0.0, 0.0)
        self.priv_votes = VoteInterval(0.0, 0.0)
        return result

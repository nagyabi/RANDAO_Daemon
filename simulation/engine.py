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

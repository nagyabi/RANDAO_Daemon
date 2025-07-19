from collections import defaultdict
from dataclasses import dataclass

from frozendict import frozendict

from tree.utils import ActionSlot, Slot
from utils import PROPOSER_BOOST

# --- START OF TRUSTED REGION --- #
@dataclass(frozen=True)
class Block:
    slot: int
    parent_slot: int
    votes: float
    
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
    stuck: bool
    
    def head(self) -> int:
        slot_to_acc_votes: dict[int, float] = {}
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
        
        head = self.base_head_slot
        while head in slot_to_desc:
            votes = [(desc, slot_to_acc_votes[desc]) for desc in slot_to_desc[head]]
            best = max(votes, key=lambda x: x[1])
            assert all([vote < best[1] for slot, vote in votes if slot != best[0]])
            head = best[0]
        
        
        return head

    def progress(self, proposed: list[ProposeBlock], votes: list[Vote]) -> "Engine":
        assert not self.stuck
        new_blocks = dict(self.blocks)
        new_remaining_votes = dict(self.remaining_votes)
        new_stuck = False
        head = self.head()
        if self.slot.phase == 0:
            if self.slot_to_owner[self.slot.num] == "H":
                assert not proposed
                assert not votes
                new_blocks[self.slot.num] = Block(
                    slot=self.slot.num,
                    parent_slot=head,
                    votes=0.0,
                    on_time=True,
                )
            else:
                for prop in proposed:
                    assert prop.block.slot not in new_blocks
                    assert not prop.block.on_time or prop.block.slot == self.slot.num
                    assert prop.block.votes == 0.0
                    new_blocks[prop.block.slot] = prop.block
                
                for vote in votes:
                    assert vote.from_slot != self.slot.num # only previous, not the time for voting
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
                stuck=False,
            )
            adv_head = advance.head()
            assert adv_head == head # whether getting the new votes or not, it should not influence current voting
            
            if self.slot.num in self.remaining_votes:
                if head != self.base_head_slot:
                    
                    new_blocks[head] = Block(
                        slot=new_blocks[head].slot,
                        parent_slot=new_blocks[head].parent_slot,
                        votes=new_blocks[head].votes + 1 - self.slot_to_alphas[self.slot.num],
                        on_time=new_blocks[head].on_time,
                    )
                for vote in votes:
                    if vote.from_slot == self.slot.num:
                        assert new_remaining_votes[vote.from_slot] >= vote.amount
                        assert vote.from_slot >= vote.to_slot
                        new_remaining_votes[vote.from_slot] -= vote.amount
                        new_blocks[vote.to_slot] = Block(
                            slot=new_blocks[vote.to_slot].slot,
                            parent_slot=new_blocks[vote.to_slot].parent_slot,
                            votes=new_blocks[vote.to_slot].votes + vote.amount,
                            on_time=new_blocks[vote.to_slot].on_time,
                        )
            else:
                new_stuck = True

        return Engine(
            base_head_slot=self.base_head_slot,
            slot=Slot(self.slot.num + self.slot.phase, phase=(self.slot.phase + 1) % 2),
            slot_to_alphas=self.slot_to_alphas,
            slot_to_owner=self.slot_to_owner,
            blocks=frozendict(new_blocks),
            remaining_votes=frozendict(new_remaining_votes),
            stuck=new_stuck,
        )
# --- EOF TRUSTED REGION --- #

            
            
                
        # watch out for same slot votes not counting
        
        # H - 0:  NO BLOCKS, NO VOTES
        
        if self.slot.phase == 0: # proposing
            pass

@dataclass
class ActionTransformer:
    def __init__(self, base_slot: int, attack_string: str, ):
        self.reset(base_slot)
        
    def reset(self, base_slot: int) -> None:
        self.base_slot = base_slot
        self.todo_actions: list[ActionSlot] = []
        self.index = 0
        self.normal = True
        
        self.privprop_blocks: list[int] = []
        
        self.withheld_blocks: list[int] = []
        
        
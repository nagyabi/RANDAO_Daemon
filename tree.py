from dataclasses import dataclass
from enum import Enum
from typing import Sequence


class ActionType(Enum):
    PROPOSE = "PROPOSE"
    MISS = "MISS"
    WITHHOLD = "WITHHOLD"
    PRIV_PROPOSE = "PRIV_PROPOSE"
    RELEASE_PRIVPROP = "RELEASE_PRIVPROP"
    RELEASE_WITHHELD = "RELEASE_WITHHELD"
    RELEASE_ALL_WITHHELD = "RELEASE_ALL_WITHHELD"
    VOTE_STRONG = "VOTE_STRONG"
    VOTE_WEEK = "VOTE_WEEK"
    REGRET = "REGRET"
    VOTE_NORMALLY = "VOTE_NORMALLY"
    KEEP_VOTES = "KEEP_VOTES"

@dataclass
class ActionSlot:
    action: ActionType
    slot: int
    reference_slot: int | None = None


class LinkState(Enum):
    SOLID = 1 # solid action
    WEAK = 0 # While noforking or regret are possible actions, these do NOT justify a node.

class NodeState(Enum):
    JUSTIFIED = 1 # reduced or there is a solid link leading to a justified node
    ABORTED = 0

@dataclass
class BaseLink:
    actions: Sequence[ActionSlot]
    node: "BaseNode"
    state: LinkState

@dataclass
class BaseNode:
    slot: int
    state: NodeState
    
    # reduced: bool # whether its reduced to a previous state
    
    
    
    
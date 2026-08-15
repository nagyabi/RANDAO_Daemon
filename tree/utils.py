from dataclasses import dataclass, field
from enum import Enum
from numbers import Real
from typing import Generic, Literal, Sequence, TypeVar
from functools import total_ordering

import numpy as np

from mdp.distribution import T_Distribution


@dataclass(frozen=True)
class VoteInterval:
    low: float
    up: float

    def __eq__(self, other: "Real | VoteInterval"):
        if isinstance(other, Real):
            return self.low == self.up == other
        elif isinstance(other, VoteInterval):
            return self.low == other.low and self.up == other.up
        return False

    def __add__(self, other: "Real | VoteInterval") -> "VoteInterval":
        if isinstance(other, Real):
            return VoteInterval(self.low + other, self.up + other)
        elif isinstance(other, VoteInterval):
            return VoteInterval(self.low + other.low, self.up + other.up)
        raise ValueError

    def __neg__(self) -> "VoteInterval":
        return VoteInterval(-self.up, -self.low)

    def __sub__(self, other: "Real | VoteInterval") -> "VoteInterval":
        return self.__add__(other.__neg__())

    def __lt__(self, other: "Real | VoteInterval") -> bool | None:
        if isinstance(other, Real):
            if self.low <= other <= self.up:
                return None
            return self.up < other
        elif isinstance(other, VoteInterval):
            if self.up < other.low:
                return True
            if self.low > other.up:
                return False
            return None
        raise ValueError

    def __le__(self, other: "Real | VoteInterval") -> bool | None:
        if isinstance(other, Real):
            if self.low < other < self.up:
                return None
            return self.up <= other
        elif isinstance(other, VoteInterval):
            if self.up <= other.low:
                return True
            if self.low >= other.up:
                return False
            return None
        raise ValueError

    def __gt__(self, other: "Real | VoteInterval") -> bool | None:
        return other.__lt__(self)

    def __ge__(self, other: "Real | VoteInterval") -> bool | None:
        return other.__le__(self)


class ActionType(Enum):
    PROPOSE = "PROPOSE"
    MISS = "MISS"
    WITHHOLD = "WITHHOLD"
    PRIV_PROPOSE = "PRIV_PROPOSE"
    RELEASE_PRIVPROP = "RELEASE_PRIVPROP"
    RELEASE_WITHHELD = "RELEASE_WITHHELD"
    RELEASE_ALL_WITHHELD = "RELEASE_ALL_WITHHELD"
    VOTE_STRONG = "VOTE_STRONG"
    FORK_STRONG = "FORK_STRONG"
    VOTE_WEAK = "VOTE_WEAK"
    FLUSH = "FLUSH"
    VOTE_NORMALLY = "VOTE_NORMALLY"
    KEEP_VOTES = "KEEP_VOTES"


@total_ordering
@dataclass(frozen=True)
class Slot:
    num: int
    phase: int

    def __le__(self, other: "Slot") -> bool:
        if self.num == other.num:
            return self.phase <= other.phase
        return self.num < other.num

    def __lt__(self, other: "Slot") -> bool:
        if self.num == other.num:
            return self.phase < other.phase
        return self.num < other.num

    def progress(self) -> "Slot":
        return Slot(self.num + self.phase, (self.phase + 1) % 2)


@dataclass
class ActionSlot:
    action: ActionType
    slot: Slot
    reference_slot: int | None = None

T_EvalLike = TypeVar("T_EvalLike")
@dataclass
class EvalEntry(Generic[T_Distribution]):
    distributions: dict[str, T_Distribution] = field(
        default_factory=dict
    )  # printer -> distribution
    const_min: float = float("-inf")



@dataclass
class BaseLink(Generic[T_EvalLike]):
    actions: Sequence[ActionSlot]
    printer: str
    node: "BaseNode[T_EvalLike]"
    data: dict[str, T_EvalLike] = field(
        default_factory=dict
    )  # prefix -> eval_entry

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
class BaseNode(Generic[T_EvalLike]):
    slot: Slot
    links: list[BaseLink[T_EvalLike]]
    reduced: bool  # whether its reduced to a previous state
    data: dict[str, T_EvalLike] = field(
        default_factory=dict
    )  # prefix -> eval_entry
    printer_slot: int = None

    def print(self, intend: str = ""):
        print(f"{intend}STATE")
        print(f"{intend}Slot: {self.slot.num} - {self.slot.phase}")
        print(f"{intend}Links:")
        for link in self.links:
            link.print(intend=intend + "  ")

@dataclass
class SimpleVertex:
    id: int
    slot: int
    printer_slot: int
    links: list[int]
    

@dataclass
class SimpleEdge:
    id: int
    printer_len: int
    printer: int
    node: int

def serialize_tree(vertices: list[SimpleVertex], edges: list[SimpleEdge]):
    # vertices and edges shall be sorted based on id=0..
    vec_slots = np.array([v.slot for v in vertices], dtype=np.uint32)
    vec_printer_slots = np.array([v.printer_slot for v in vertices], dtype=np.uint32)
    vec_to_start = np.zeros_like(vec_slots)
    edge_node = np.array([e.node for e in edges], dtype=np.uint32)
    edge_printer_lens = np.array([e.printer_len for e in edges], dtype=np.uint32)
    edge_printers = np.array([e.printer for e in edges], dtype=np.uint32)
    connection_offset: list[int] = []
    for v in vertices:
        vec_to_start[v.id] = len(connection_offset)
        for l in v.links:
            connection_offset.append(l)
    
    return (
        vec_slots,
        vec_printer_slots,
        vec_to_start,
        np.array(connection_offset),
        edge_node,
        edge_printer_lens,
        edge_printers,
    )


@dataclass
class HonestRegion:
    first: BaseNode
    clean_out: BaseNode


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
    pre_actions: list[ActionSlot]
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
    withheld_blocks: tuple[int, ...]


@dataclass
class LongForkEntry(LongForkPossib):
    node: BaseNode


def fork_between(
    act_latest: LongForkEntry, roi: str, slot_start: int
) -> list[LongForkPossib]:
    res: list[LongForkPossib] = []
    num_of_as = roi.count("A")
    for cfg in range(2**num_of_as):
        b_cfg = bin(cfg)[2:].rjust(num_of_as, "0")
        ind_of_A = 0
        actions: list[ActionSlot] = []
        fork_printer: list[str] = []
        regret_printer: list[str] = []
        withheld: list[int] = []
        for sl, st in enumerate(roi, start=slot_start):
            if st == "A":
                actions.append(
                    ActionSlot(
                        action=(
                            ActionType.PROPOSE
                            if b_cfg[ind_of_A] == "0"
                            else ActionType.WITHHOLD
                        ),
                        slot=Slot(sl, phase=0),
                    )
                )

                fork_printer.append("N" if b_cfg[ind_of_A] == "0" else "C")
                regret_printer.append("C" if b_cfg[ind_of_A] == "0" else "N")
                if b_cfg[ind_of_A] == "1":
                    withheld.append(sl)
                ind_of_A += 1
            else:
                fork_printer.append("N")
                regret_printer.append("C")

        res.append(
            LongForkPossib(
                actions=actions,
                fork_printer=act_latest.fork_printer + "".join(fork_printer),
                regret_printer=act_latest.regret_printer + "".join(regret_printer),
                withheld_blocks=tuple([*act_latest.withheld_blocks, *withheld]),
            )
        )
    return res

from frozendict import frozendict
import pytest
from tree.utils import Slot, VoteInterval
from validation.engine import Block, Engine, ProposeBlock, Vote


arguments = [
    (27, 0.199, False),
    (28, 0.199, False),
    (29, 0.199, False),
    (30, 0.199, False),
    (31, 0.199, False),
    (32, 0.199, False),
    (27, 0.2001, True),
    (28, 0.2001, True),
    (29, 0.2001, True),
    (30, 0.2001, True),
    (31, 0.2001, True),
    (32, 0.2001, True),
]


@pytest.mark.parametrize("base_slot, alpha, success", arguments)
def test_simple_ex_ante(base_slot: int, alpha: float, success: bool):
    engine = Engine(
        base_head_slot=base_slot,
        slot=Slot(base_slot + 1, 0),
        slot_to_alphas=frozendict(
            {base_slot + 1: alpha, base_slot + 2: alpha}
        ),  # minimal info
        slot_to_owner=frozendict(
            {base_slot + 1: "A", base_slot + 2: "H", base_slot + 3: "A"}
        ),
        blocks=frozendict({}),
        remaining_votes=frozendict({base_slot + 1: alpha, base_slot + 2: alpha}),
        stuck=False,
    )

    n_plus_1_1 = engine.progress(
        proposed=[],
        votes=[],
    )
    n_plus_2_0 = n_plus_1_1.progress(
        proposed=[],
        votes=[],
    )
    n_plus_2_1 = n_plus_2_0.progress(
        proposed=[],
        votes=[],
    )
    n_plus_3_0 = n_plus_2_1.progress(
        proposed=[
            ProposeBlock(
                block=Block(
                    slot=base_slot + 1,
                    parent_slot=base_slot,
                    votes=VoteInterval(0.0, 0.0),
                    on_time=False,
                ),
            )
        ],
        votes=[
            Vote(
                from_slot=base_slot + 1,
                to_slot=base_slot + 1,
                amount=alpha,
            ),
            Vote(
                from_slot=base_slot + 2,
                to_slot=base_slot + 1,
                amount=alpha,
            ),
        ],
    )
    assert n_plus_3_0.head() == base_slot + 2

    n_plus_3_1 = n_plus_3_0.progress(
        proposed=[
            ProposeBlock(
                block=Block(
                    slot=base_slot + 3,
                    parent_slot=base_slot + 1,
                    votes=VoteInterval(0.0, 0.0),
                    on_time=True,
                ),
            )
        ],
        votes=[],
    )
    if success:
        assert n_plus_3_1.head() == base_slot + 3
    else:
        assert n_plus_3_1.head() == base_slot + 2

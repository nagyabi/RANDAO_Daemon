import time

import pytest
from fast_value_iteration import value_function
from mdp.distribution import binom_compressed, max_dists
from mdp.evaluate import count_vert, evaluate, evaluate_fast
from tree.tree import convert_to_simple, cut_printer, delete_single_choices, generate_tree, simplify_trees, union_tree
from simulation.votes import VoteSimulator
from tree.utils import serialize_tree
import numpy as np

from utils import SLOTS_PER_EPOCH

arguments = [
    ("A.A", 0.12),
    ("A.H", 0.4),
    ("AH.A", 0.22),
    ("AHA.A", 0.19),
    ("AHA.A", 0.3),
    ("HAH.A", 0.27),
    ("AHAHA.H", 0.44),
    ("AAHAA.H", 0.17),
    ("AHAAAHAH.A", 0.22),
    ("AAAHHAAHAAH.A", 0.421),
    ("AHAAHA.H", 0.401),
    ("AHA.H", 0.401),
    ("AAHA.H", 0.401),
    ("AAAAHA.H", 0.11),
    ("AAAHAAAAH.A", 0.4301),
    ("AHHHA.H", 0.498),
    ("AHAAH.A", 0.43),
    ("AAAAAAAAAAAAA.H", 0.09),
    ("AAAAAAAH.A", 0.09),
    ("AHHHHA.A", 0.499),
    ("AHH.A", 0.39),
    ("AAAAHHHAAAHAAAH.A", 0.471),
    ("AAAHHAAAAHAAHAHAAAHA.A", 0.462),
]

@pytest.mark.parametrize("attack_string, alpha", arguments)
def test_fast_value_iteration_by_comparison(attack_string: str, alpha: float):
    before, _ = attack_string.split(".")
    
    trees = generate_tree(
        attack_string=attack_string,
        alphas=[alpha] * len(before),
        splitting=True,
    )


    approx_dist = binom_compressed(alpha, size=128)
    distribution = approx_dist.distribution;

    union_tree(trees)
    delete_single_choices(trees)
    simplify_trees(trees)
    cut_printer(trees)

    min_slot = min(slot for slot, node in trees.items() if node is not None)
    tree = trees[min_slot]

    evaluate_fast(
        attack_string=attack_string,
        trees=trees,
        base_dist=approx_dist,
        node=tree,
    )

    eval_entry = trees[min_slot].data[""]
    distr = max_dists(list(eval_entry.distributions.values()))
    distr = distr.max_const(eval_entry.const_min)
    exp_val_diff = distr.expected_value()
    
    vertices, edges = convert_to_simple(tree)

    (
        vec_slots,
        vec_printer_slots,
        vec_to_start,
        connection_offset,
        edge_node,
        edge_printer_lens,
        edge_printers
    ) = serialize_tree(vertices, edges)


    assert len(set(connection_offset)) == len(connection_offset)
    assert max(connection_offset) == len(connection_offset) - 1
    assert min(connection_offset) == 0
    assert len(set([int(n) for n in edge_node])) + 1 == len(vec_slots)

    before = before[len(before) - (SLOTS_PER_EPOCH - min_slot):]
    
    ats_int = np.uint32(int(before.replace("A", "0").replace("H", "1")[::-1], 2))
    fast_average = value_function(
        ats_int,
        vec_slots,
        vec_printer_slots,
        vec_to_start,
        connection_offset,
        edge_node,
        edge_printer_lens,
        edge_printers,
        distribution=distribution,
        use_sac=True,
    )
    assert abs(fast_average - exp_val_diff) < 5e-3

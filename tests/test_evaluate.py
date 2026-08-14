import numpy as np
import pytest

from mdp.evaluate import evaluate, evaluate_fast
from mdp.distribution import ApproximatedDistribution, binom_compressed, max_dists
from mdp.utils import all_known
from tree.tree import cut_printer, delete_single_choices, generate_tree, reset_tree, simplify_trees, union_tree
from tree.utils import BaseNode, EvalEntry
from utils import SLOTS_PER_EPOCH


arguments_all_known = [
    ("AH", "", 30, 30, {"CN", "NN"}),
    ("AH", "", 31, 30, {"CN", "NN"}),
    ("AH", "C", 31, 30, {"CN"}),
    ("AH", "N", 31, 30, {"NN"}),
    ("AH", "", 32, 30, {"CN", "NN", "NC", "CC"}),
    ("AH", "C", 32, 30, {"CN", "CC"}),
]


@pytest.mark.parametrize("before, printer, slot, slot_0, exp", arguments_all_known)
def test_all_known(before: str, printer: str, slot: int, slot_0: int, exp: set[str]):
    assert exp == all_known(before, printer, slot, slot_0)


arguments_eval = [
    ("A.A", [0.12]),
    ("A.H", [0.4]),
    ("AH.A", [0.201, 0.22]),
    # ("AH.A", [0.12, 0.15]),
    ("AHA.A", [0.19, 0.22, 0.21]),
    ("AHA.A", [0.3, 0.31, 0.29]),
    ("HAH.A", [0.27, 0.28, 0.28]),
    ("AHAHA.H", [0.44] * 5),
    ("AAHAA.H", [0.17] * 5),
    ("AHAAAHAH.A", [0.22] * 8),
    ("AAAHHAAHAAH.A", [0.421] * 11)
]


@pytest.mark.parametrize("attack_string, alphas", arguments_eval)
def test_evaluate(attack_string: str, alphas: list[float]):
    alpha = alphas[0]
    dist_len = 16
    base_dist = binom_compressed(alpha, dist_len)

    trees: dict[int, BaseNode[EvalEntry[ApproximatedDistribution]] | None] = generate_tree(
        attack_string, alphas=alphas, splitting=True
    )

    union_tree(trees)

    min_slot = min([slot for slot, tree in trees.items() if tree is not None])
    before, after = attack_string.split(".")
    l_bef = len(before)
    slot_0 = SLOTS_PER_EPOCH - l_bef
    general_prefix = "C" * (min_slot - slot_0)

    evaluate(
        attack_string=attack_string,
        trees=trees,
        base_dist=lambda _: base_dist,
        node=trees[min_slot],
        printers=frozenset({general_prefix}),
        sacrifice_func=None,
    )
    eval_entry = trees[min_slot].data[general_prefix]
    distr = max_dists(list(eval_entry.distributions.values()))
    distr = distr.max_const(eval_entry.const_min)
    exp_val = distr.expected_value()
    reset_tree(trees)

    def sacrifice(printer: str) -> int:
        assert len(printer) >= l_bef
        return sum([a == "A" and p == "N" for a, p in zip(before, printer)])

    def eval_data(data: EvalEntry[ApproximatedDistribution]) -> float:
        if not data.distributions:
            return data.const_min
        distr = max_dists(list(data.distributions.values()))
        return distr.max_const(data.const_min).expected_value()

    measurements: list[int] = []
    for i in range(70000):
        generator = np.random.default_rng(seed=i)
        tree = trees[min_slot]
        # slot = min_slot
        printer = general_prefix

        knowledge: dict[str, ApproximatedDistribution] = {}
        assert tree is not None

        while not tree.reduced:
            needs_knowledge = all_known(
                before, printer, tree.slot.num + tree.slot.phase, slot_0
            )

            needs_knowledge -= set(knowledge)
            for new_knowledge in needs_knowledge:
                knowledge[new_knowledge] = ApproximatedDistribution(
                    np.array(
                        [generator.binomial(SLOTS_PER_EPOCH, alpha)] * dist_len, dtype=np.float64
                    )
                )

            dists = lambda state: (
                knowledge[state[:l_bef]] if state[:l_bef] in knowledge else base_dist
            )

            evaluate(
                attack_string=attack_string,
                trees=trees,
                base_dist=dists,
                node=tree,
                printers=frozenset({printer}),
                sacrifice_func=None,
            )

            best_link = max(tree.links, key=lambda link: eval_data(link.data[printer]))

            printer = (printer + best_link.printer)[:l_bef]
            tree = best_link.node
            reset_tree(trees)

        if printer in knowledge:
            reward = knowledge[printer].distribution[0]
        else:
            reward = generator.binomial(SLOTS_PER_EPOCH, alpha)
        measurements.append(reward - sacrifice(printer))
    avg = sum(measurements) / len(measurements)
    assert abs(avg - exp_val) < 0.07


@pytest.mark.parametrize("attack_string, alphas", arguments_eval)
def test_equivalence(attack_string: str, alphas: list[float]):
    alpha = alphas[0]
    dist_len = 8
    base_dist = binom_compressed(alpha, dist_len)

    trees: dict[int, BaseNode[EvalEntry[ApproximatedDistribution]] | None] = generate_tree(
        attack_string, alphas=alphas
    )

    union_tree(trees)
    min_slot = min([slot for slot, tree in trees.items() if tree is not None])
    before, after = attack_string.split(".")
    l_bef = len(before)
    slot_0 = SLOTS_PER_EPOCH - l_bef
    general_prefix = "C" * (min_slot - slot_0)

    evaluate(
        attack_string=attack_string,
        trees=trees,
        base_dist=lambda _: base_dist,
        node=trees[min_slot],
        printers=frozenset({general_prefix}),
        sacrifice_func=None,
    )
    eval_entry = trees[min_slot].data[general_prefix]
    distr = max_dists(list(eval_entry.distributions.values()))
    distr = distr.max_const(eval_entry.const_min)
    exp_val = distr.expected_value()
    
    reset_tree(trees)
    cut_printer(trees)
    delete_single_choices(trees)
    simplify_trees(trees)
    evaluate_fast(
        attack_string=attack_string,
        trees=trees,
        base_dist=base_dist,
        node=trees[min_slot],
    )
    
    eval_entry = trees[min_slot].data[""]
    distr = max_dists(list(eval_entry.distributions.values()))
    distr = distr.max_const(eval_entry.const_min)
    exp_val_diff = distr.expected_value()
    assert exp_val == exp_val_diff
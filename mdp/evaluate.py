from typing import Callable

import numpy as np
from mdp.distribution import (
    ApproximatedDistribution,
    T_Distribution,
    compress_distribution,
    max_dists,
)
from tree.tree import generate_tree, union_tree
from tree.utils import BaseLink, BaseNode, EvalEntry


def evaluate(
    attack_string: str,
    trees: dict[int, BaseNode[T_Distribution] | None],
    base_dist: Callable[[str], T_Distribution],
    node: BaseNode,
    printers: frozenset[str],
):
    before, _ = attack_string.split(".")
    slot_0 = 32 - len(before)
    l_bef = len(before)

    def sacrifice(printer: str) -> int:
        return sum([a == "A" and p == "N" for a, p in zip(before, printer)])

    def known(printer: str, slot: int) -> bool:
        return all(
            [
                a == "A" or p == "N"
                for a, p in zip(before[slot - slot_0 :], printer[slot - slot_0 :])
            ]
        )

    def evaluate_rec(
        node: BaseNode[T_Distribution], printers: frozenset[str]
    ) -> BaseLink[T_Distribution] | None:
        new_prefixes = printers - set(node.data)
        if node.reduced:
            assert not node.links
            assert node.slot.num not in trees

            for prefix in new_prefixes:
                node.data[prefix] = EvalEntry(
                    {prefix: base_dist(prefix).increase_sacrifice(sacrifice(prefix))},
                )
            return
        if not new_prefixes:
            return

        for link in node.links:
            new_printers: frozenset[str] = frozenset(
                {(prefix + link.printer)[:l_bef] for prefix in new_prefixes}
            )
            evaluate_rec(link.node, new_printers)

        curr_slot = node.slot.num + node.slot.phase

        for prefix in new_prefixes:
            eval_entry = EvalEntry[T_Distribution]()

            for link in node.links:
                new_prefix: str = (prefix + link.printer)[:l_bef]
                link.data[prefix] = EvalEntry(
                    distributions={},
                    const_min=link.node.data[new_prefix].const_min,
                )
                # link_slot = link.node.slot.num + link.node.slot.phase

                unknown_dists: list[T_Distribution] = [
                    dist
                    for printer, dist in link.node.data[
                        new_prefix
                    ].distributions.items()
                    if not known(printer, curr_slot)
                ]
                if unknown_dists:
                    unknown_dist = max_dists(unknown_dists)
                else:
                    unknown_dist = None

                any_known = False
                for printer, dist in link.node.data[new_prefix].distributions.items():
                    if known(printer, curr_slot):
                        any_known = True
                        if unknown_dist:
                            new_dist = dist.max_unknown(unknown_dist)
                        else:
                            new_dist = dist
                        link.data[prefix].distributions[printer] = new_dist
                        if printer in eval_entry.distributions:
                            eval_entry.distributions[printer] = (
                                eval_entry.distributions[printer].max_same(new_dist)
                            )
                        else:
                            eval_entry.distributions[printer] = new_dist

                if not any_known:
                    assert unknown_dist is not None
                    link.data[prefix].const_min = max(
                        link.data[prefix].const_min, unknown_dist.expected_value()
                    )
                eval_entry.const_min = max(
                    eval_entry.const_min, link.data[prefix].const_min
                )

            for printer in list(eval_entry.distributions):
                eval_entry.distributions[printer] = eval_entry.distributions[
                    printer
                ].max_const(eval_entry.const_min)

            node.data[prefix] = eval_entry

    evaluate_rec(node, printers)


if __name__ == "__main__":
    alpha = 0.39999

    dist_np = np.sort(np.random.binomial(32, alpha, 1024 * 128))
    dist = ApproximatedDistribution(
        compress_distribution(distribution=dist_np, out_size=8)
    )
    attack_string = "AHHA.H"
    trees = generate_tree(
        attack_string, alphas=[alpha] * len(attack_string.split(".")[0])
    )

    union_tree(trees)

    evaluate(
        attack_string=attack_string,
        trees=trees,
        base_dist=lambda _: dist,
        node=trees[min(trees)],
        printers=frozenset({""}),
    )
    eval_entry = trees[min(trees)].data[""]
    distr = max_dists(list(eval_entry.distributions.values()))
    distr = distr.max_const(eval_entry.const_min)
    exp_val = distr.expected_value()
    print(exp_val)
    print(exp_val / 32 * 100)

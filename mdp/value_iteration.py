from dataclasses import dataclass
import os
from typing import Sequence

import numpy as np
from tqdm import tqdm
from mdp.evaluate import evaluate
from mdp.distribution import ApproximatedDistribution, binom_compressed, max_dists
from mdp.utils import epoch_string
from simulation.votes import VoteSimulator
from tree.tree import generate_tree, reset_tree, union_tree
from tree.utils import BaseNode
import ruptures as rpt

from utils import CACHE_FOLDER


@dataclass(frozen=True)
class AttackStringVotes:
    attack_string: str
    votes: tuple[float, ...]


class ValueIteration:
    def __init__(
        self,
        size_postfix: int,
        epoch_sample_size: int,
        votes_sample: int,
        number_of_validators: int,
        number_of_adv_validators: int,
        dist_compression_size: int,
        diff_cluster_size: int,
    ):
        self.size_postfix = size_postfix
        self.alpha = number_of_adv_validators / number_of_validators
        self.votes_sim = VoteSimulator(number_of_validators, number_of_adv_validators)
        self.votes_sim.grind(votes_sample)
        # self.epoch_sample_size = epoch_sample_size
        self.dist_compression_size = dist_compression_size
        self.diff_cluster_size = diff_cluster_size

        self.base_strings = self.sample_base_attack_string_prefixes(epoch_sample_size)
        self.attack_strings = [
            AttackStringVotes(f"{base_entry.attack_string}.{end}", base_entry.votes)
            for base_entry in self.base_strings
            for end in ["A", "H"]
        ]
        self.trees: dict[
            AttackStringVotes, dict[int, BaseNode[ApproximatedDistribution] | None]
        ] = {}  # for easier cache implementation later
        self.build_trees()

        self.end_string_to_diff: dict[int, dict[AttackStringVotes, float]] = {}
        self.base_values: dict[int, dict[AttackStringVotes, float]] = {}
        self.values: dict[int, dict[float, dict[AttackStringVotes, float]]] = {}
        self.iteration_num = 0

        self.folder = os.path.join(CACHE_FOLDER, "value_iteration", "")

        self.init_values()

    def sample_base_attack_string_prefixes(
        self, amount: int
    ) -> list[AttackStringVotes]:
        return [
            AttackStringVotes(
                attack_string=epoch_string(self.alpha)[-self.size_postfix :],
                votes=tuple(self.votes_sim()[-self.size_postfix :]),
            )
            for _ in range(amount)
        ]

    def build_trees(self) -> None:
        missing = set(self.attack_strings) - set(self.trees)
        for entry in missing:
            trees = generate_tree(attack_string=entry.attack_string, alphas=entry.votes)
            union_tree(trees)
            self.trees[entry] = trees

    def init_values(self) -> None:
        self.iteration_num = 1
        self.end_string_to_diff[0] = {
            end_string: 0.0 for end_string in self.base_strings
        }
        self.base_values[0] = {end_string: 0.0 for end_string in self.base_strings}
        self.values[0] = {0.0: {}}
        for attack_string in self.attack_strings:
            self.values[0][0.0][attack_string] = 0.0

    def base_dist(
        self, dists: dict[AttackStringVotes, list[float]]
    ) -> ApproximatedDistribution:
        pass

    def iteration(self):
        true_diffs: dict[AttackStringVotes, float] = {}
        self.base_values[self.iteration_num] = {}
        for base_string_e_plus_1 in tqdm(
            self.base_strings, desc=f"Iteration {self.iteration_num}"
        ):
            as_H = AttackStringVotes(
                base_string_e_plus_1.attack_string + ".H", base_string_e_plus_1.votes
            )
            as_A = AttackStringVotes(
                base_string_e_plus_1.attack_string + ".A", base_string_e_plus_1.votes
            )
            true_diff = 0.0
            base = 0.0
            for base_string_e_plus_2 in self.base_strings:
                diff_prev = self.end_string_to_diff[self.iteration_num - 1][
                    base_string_e_plus_2
                ]
                pre = self.values[self.iteration_num - 1][diff_prev]
                true_diff += pre[as_A] - pre[as_H]
                base += (
                    pre[as_H]
                    + self.base_values[self.iteration_num - 1][base_string_e_plus_2]
                    + base_string_e_plus_2.attack_string.count("A")
                    # + (32 - 1 - self.size_postfix) * self.alpha
                )

            true_diffs[base_string_e_plus_1] = true_diff / len(self.base_strings)
            self.base_values[self.iteration_num][base_string_e_plus_1] = base / len(
                self.base_strings
            )
        min_base = min(self.base_values[self.iteration_num].values())
        self.base_values[self.iteration_num] = {
            attack_string: value - min_base
            for attack_string, value in self.base_values[self.iteration_num].items()
        }
        diff_data = np.sort(np.array(list(true_diffs.values()), dtype=np.float64))
        algo = rpt.Dynp(model="l2", min_size=1, jump=1).fit(diff_data)
        breakpoints: list[int] = algo.predict(n_bkps=self.diff_cluster_size - 1)

        assert breakpoints[0] > 0

        mapping: dict[float, float] = {}
        for start, end in zip(breakpoints[-2::-1] + [0], breakpoints[::-1]):
            val = np.average(diff_data[start:end])
            for ind in range(start, end):
                mapping[diff_data[ind]] = val

        self.end_string_to_diff[self.iteration_num] = {}
        for base_string, true_value in true_diffs.items():
            self.end_string_to_diff[self.iteration_num][base_string] = mapping[
                true_value
            ]

        self.values[self.iteration_num] = {}
        for diff in set(self.end_string_to_diff[self.iteration_num].values()):
            self.values[self.iteration_num][diff] = {}
            base_dist = binom_compressed(
                alpha=self.alpha, size=self.dist_compression_size, diff=diff
            )
            for attack_string in self.attack_strings:
                before, _ = attack_string.attack_string.split(".")
                trees = self.trees[attack_string]
                reset_tree(trees)
                viable_slots = [
                    slot for slot, node in trees.items() if node is not None
                ]
                if viable_slots:
                    min_slot = min(viable_slots)
                    base_printer = "C" * (min_slot - (32 - len(before)))
                    evaluate(
                        attack_string=attack_string.attack_string,
                        trees=trees,
                        base_dist=lambda _: base_dist,
                        node=trees[min_slot],
                        printers=frozenset({base_printer}),
                        sacrifice_func=None,
                    )

                    eval_entry = trees[min_slot].data[base_printer]

                    distr: ApproximatedDistribution = max_dists(
                        list(eval_entry.distributions.values())
                    )
                    distr = distr.max_const(eval_entry.const_min)
                    exp_val = distr.expected_value()
                    self.values[self.iteration_num][diff][attack_string] = exp_val

                else:
                    base_exp = base_dist.expected_value()
                    self.values[self.iteration_num][diff][attack_string] = base_exp

        self.iteration_num += 1


def main():
    value_iteration = ValueIteration(
        size_postfix=10,
        epoch_sample_size=256,
        votes_sample=5_000,
        number_of_adv_validators=int(1_000_000 * 0.2201),
        number_of_validators=1_000_000,
        dist_compression_size=8,
        diff_cluster_size=4,
    )
    value_iteration.iteration()
    value_iteration.iteration()
    value_iteration.iteration()
    value_iteration.iteration()
    print(value_iteration.values[3])


if __name__ == "__main__":
    main()

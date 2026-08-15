from collections import defaultdict
from dataclasses import dataclass
import gc
import json
import os
import pickle
from matplotlib import pyplot as plt
from scipy.stats import binom

import numpy as np
from tqdm import tqdm
from fast_value_iteration import value_function
from mdp.evaluate import evaluate, evaluate_fast
from mdp.distribution import (
    ApproximatedDistribution,
    binom_compressed,
    compress_distribution,
    max_dists,
    slot_capture_dist,
)
from mdp.utils import epoch_string, optimal_slicing
from simulation.votes import IVotes, SingularVotes, VoteSimulator
from tree.tree import convert_to_simple, cut_printer, delete_single_choices, generate_tree, reset_tree, simplify_trees, union_tree
from tree.utils import BaseNode, serialize_tree

from utils import CACHE_FOLDER, SLOTS_PER_EPOCH, get_cache_folder, read_depracated


@dataclass(frozen=True)
class AttackStringVotes:
    attack_string: str
    votes: tuple[float, ...]


class ValueIteration:
    base_strings: list[AttackStringVotes]
    attack_strings: list[AttackStringVotes]
    end_string_to_diff: dict[int, dict[AttackStringVotes, float]]
    base_values: dict[int, dict[AttackStringVotes, float]]
    values: dict[int, dict[float, dict[AttackStringVotes, float]]]
    diff_to_dist: dict[int, dict[float, ApproximatedDistribution]]
    iteration_num: int
    slot_capture: bool
    splitting: bool
    realistic_votes: bool
    votes_sim: IVotes

    def __init__(
        self,
        size_postfix: int,
        epoch_sample_size: int,
        votes_sample: int,
        number_of_validators: int,
        number_of_adv_validators: int,
        dist_compression_size: int,
        diff_cluster_size: int,
        slot_capture: bool,
        tree_batching: int = 200,
        splitting: bool = True,
        realistic_votes: bool = True
    ):
        self.size_postfix = size_postfix
        self.alpha = number_of_adv_validators / number_of_validators
        if realistic_votes:
            self.votes_sim = VoteSimulator(number_of_validators, number_of_adv_validators)
        else:
            self.votes_sim = SingularVotes(alpha=number_of_adv_validators / number_of_validators)
        self.votes_sim.grind(votes_sample)
        self.epoch_sample_size = epoch_sample_size
        self.dist_compression_size = dist_compression_size
        self.diff_cluster_size = diff_cluster_size
        self.tree_batching = tree_batching
        self.slot_capture = slot_capture
        self.splitting = splitting
        self.realistic_votes = realistic_votes
        
        splitting_plus = ("" if splitting else f",splitting=False") + ("" if realistic_votes else ",realistic_votes=False")

        folder = os.path.join(
            CACHE_FOLDER,
            "value_iteration",
            f"adv={number_of_adv_validators},"
            f"all={number_of_validators},"
            f"size={size_postfix},"
            f"sample={epoch_sample_size},"
            f"distsize={dist_compression_size},"
            f"clusters={diff_cluster_size}" + splitting_plus,
            f"slot_capture={slot_capture}",
        )
        self.cache_folder = get_cache_folder(read_depracated(), folder)
        self.sac_function = (lambda _: 0) if self.slot_capture else None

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

    def save(self):
         with open(self.cache_file, "wb") as f:
                
            pickle.dump(
                (
                    self.base_strings,
                    self.attack_strings,
                    self.iteration_num,
                    self.end_string_to_diff,
                    self.base_values,
                    self.values,
                    self.diff_to_dist,
                ),
                f,
            )
    
    def save_safe(self):
        try:
            self.save()
        except KeyboardInterrupt as kb:
            print("Interrupted while dumping... Retrying once more...")
            self.save()
            raise kb

    def build_trees(self) -> None:
        tree_config_path = os.path.join(self.cache_folder, "tree_paths.json")

        tree_cfg: dict[str, list[int]] = {"0_tree.pkl": []}
        
        if os.path.exists(tree_config_path):
            with open(tree_config_path, "r") as f:
                tree_cfg = json.load(f)
        
        idxs_so_far = {
            index
            for indices in tree_cfg.values()
            for index in indices
        }
        
        todo_idxs: set[int] = set()
        if os.path.exists(tree_config_path):
            for fname in tree_cfg:
                if not os.path.exists(os.path.join(self.cache_folder, fname)):
                    todo_idxs.update(tree_cfg[fname])
                    print(f"Corrupt: {fname}")
        
        for idx, _ in enumerate(self.attack_strings):
            if idx not in idxs_so_far:
                todo_idxs.add(idx)
        
        todo_idxs = sorted(todo_idxs)
        if todo_idxs:
            local_trees: dict[AttackStringVotes, dict[int, BaseNode | None]] = {}
            
            file_num = 0
            while os.path.exists(os.path.join(self.cache_folder, f"{file_num}_tree.pkl")):
                file_num += 1

            
            indexed_todos: list[tuple[int, AttackStringVotes]] = [(idx, self.attack_strings[idx]) for idx in todo_idxs]
            

            for index, entry in tqdm(
                indexed_todos,
                desc="Trees",
                total=len(indexed_todos),
            ):
                trees = generate_tree(
                    attack_string=entry.attack_string, alphas=entry.votes, splitting=self.splitting,
                )
                union_tree(trees)
                delete_single_choices(trees)
                simplify_trees(trees)
                cut_printer(trees)
                local_trees[entry] = trees
                tree_cfg[f"{file_num}_tree.pkl"] = tree_cfg.get(f"{file_num}_tree.pkl", [])
                tree_cfg[f"{file_num}_tree.pkl"].append(index)
                try:
                    with open(tree_config_path, "w") as f:
                        json.dump(tree_cfg, f)
                except KeyboardInterrupt as kb:
                    print("Interrupted while saving...")
                    print("Retrying...")
                    with open(tree_config_path, "w") as f:
                        json.dump(tree_cfg, f)
                    raise kb
                if (index + 1) % self.tree_batching == 0:
                    try:
                        with open(
                            os.path.join(self.cache_folder, f"{file_num}_tree.pkl"), "wb"
                        ) as f:
                            pickle.dump(local_trees, f)
                    except KeyboardInterrupt as kb:
                        print("Interrupted while saving...")
                        print("Retrying...")
                        with open(
                            os.path.join(self.cache_folder, f"{file_num}_tree.pkl"), "wb"
                        ) as f:
                            pickle.dump(local_trees, f)
                        raise kb
                    local_trees = {}
                    file_num += 1
            if local_trees:
                try:
                    with open(
                        os.path.join(self.cache_folder, f"{file_num}_tree.pkl"), "wb"
                    ) as f:
                        pickle.dump(local_trees, f)
                except KeyboardInterrupt as kb:
                    print("Interrupted while saving...")
                    print("Retrying...")
                    with open(
                        os.path.join(self.cache_folder, f"{file_num}_tree.pkl"), "wb"
                    ) as f:
                        pickle.dump(local_trees, f)
                    raise kb

            try:
                with open(tree_config_path, "w") as f:
                    json.dump(tree_cfg, f)
            except KeyboardInterrupt as kb:
                print("Interrupted while saving...")
                print("Retrying...")
                with open(tree_config_path, "w") as f:
                    json.dump(tree_cfg, f)
                raise kb
            # assert not os.path.exists(self.cache_file) or corrupted
            self.save_safe()
        self.tree_config = {
            self.attack_strings[index]: os.path.join(self.cache_folder, path)
            for path, indices in tree_cfg.items()
            for index in indices
        }

        self.loaded_trees: dict[AttackStringVotes, dict[int, BaseNode | None]] = {}
        gc.collect()

    def load_trees(
        self, attack_string: AttackStringVotes
    ) -> dict[int, BaseNode | None]:
        if attack_string not in self.loaded_trees:
            with open(self.tree_config[attack_string], "rb") as f:
                self.loaded_trees = pickle.load(f)

        return self.loaded_trees[attack_string]

    def init_values(self) -> None:
        self.cache_file = os.path.join(self.cache_folder, "values.pkl")
        if os.path.exists(self.cache_file):
            with open(self.cache_file, "rb") as f:
                (
                    self.base_strings,
                    self.attack_strings,
                    self.iteration_num,
                    self.end_string_to_diff,
                    self.base_values,
                    self.values,
                    self.diff_to_dist,
                ) = pickle.load(f)
        else:
            base = slot_capture_dist if self.slot_capture else binom_compressed
            self.base_strings = self.sample_base_attack_string_prefixes(
                self.epoch_sample_size
            )
            self.attack_strings = [
                AttackStringVotes(f"{base_entry.attack_string}.{end}", base_entry.votes)
                for base_entry in self.base_strings
                for end in ["A", "H"]
            ]

            self.iteration_num = 1
            self.end_string_to_diff = {
                0: {end_string: 0.0 for end_string in self.base_strings}
            }
            self.base_values = {
                0: {end_string: 0.0 for end_string in self.base_strings}
            }
            self.values = {0: {0.0: {}}}
            for attack_string in self.attack_strings:
                self.values[0][0.0][attack_string] = 0.0
            self.diff_to_dist = {1: {0.0: base(self.alpha, self.dist_compression_size)}}
        
        self.save_safe()
        
        self.build_trees()

    def iteration(self) -> None:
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

                # + (32 - 1 - self.size_postfix) * self.alpha
                base += (
                    pre[as_H]
                    + self.base_values[self.iteration_num - 1][base_string_e_plus_2]
                    + (
                        0
                        if self.slot_capture
                        else base_string_e_plus_2.attack_string.count("A")
                    )
                )

            true_diffs[base_string_e_plus_1] = true_diff / len(self.base_strings)
            self.base_values[self.iteration_num][base_string_e_plus_1] = base / len(
                self.base_strings
            )
        mean_base = sum(self.base_values[self.iteration_num].values()) / len(
            self.base_values[self.iteration_num]
        )
        self.base_values[self.iteration_num] = {
            attack_string: value - mean_base
            for attack_string, value in self.base_values[self.iteration_num].items()
        }
        diff_data = np.sort(np.array(list(true_diffs.values()), dtype=np.float64))
        breakpoints: list[int] = optimal_slicing(
            diff_data, slices=self.diff_cluster_size
        )
        mapping: dict[float, float] = {}
        for end, start in zip([len(diff_data)] + breakpoints[:-1], breakpoints):
            assert start <= end  # TODO: DELETE
            val = np.average(diff_data[start:end])
            for ind in range(start, end):
                mapping[diff_data[ind]] = val
        self.end_string_to_diff[self.iteration_num] = {}
        for base_string, true_value in true_diffs.items():
            self.end_string_to_diff[self.iteration_num][base_string] = mapping[
                true_value
            ]
        self.values[self.iteration_num] = {}
        diffs = set(self.end_string_to_diff[self.iteration_num].values())
        # plt.hist(self.end_string_to_diff[self.iteration_num].values())
        # plt.show()
        print("Diff distribution:")
        stat = defaultdict(int)
        for es, diff in self.end_string_to_diff[self.iteration_num].items():
            stat[diff] += 1
        for diff, value in stat.items():
            print(f"{diff} => {value}")

        if self.iteration_num > 1:
            N = SLOTS_PER_EPOCH - 1 - self.size_postfix
            binomial = binom.pmf(np.arange(N + 1), N, self.alpha)
            self.diff_to_dist[self.iteration_num] = {}
            for diff in diffs:
                value_to_prob: dict[float, float] = defaultdict(float)
                for base_string_e_plus_2 in self.base_strings:
                    ats2 = base_string_e_plus_2.attack_string
                    value_to_prob[
                        self.base_values[self.iteration_num - 1][base_string_e_plus_2]
                        + (
                            (ats2[0] + ats2[-self.size_postfix:]).count("A")
                            #if self.slot_capture
                            #else base_string_e_plus_2.attack_string.count("A")
                        )
                    ] += 1 / len(self.base_strings)

                new: dict[float, float] = defaultdict(float)
                for v, prob in value_to_prob.items():
                    for n_prob, val in [
                        (1 - self.alpha, 0.0),
                        (self.alpha, float(not self.slot_capture) + diff),
                    ]:
                        new[v + val] += prob * n_prob

                if not self.slot_capture:
                    value_to_prob = new
                    new = defaultdict(float)

                    for v1, p1 in value_to_prob.items():
                        for v2, p2 in enumerate(binomial):
                            new[v1 + v2] += p1 * p2
                vals = sorted(list(new))
                probs = [new[v] for v in vals]
                assert np.isclose(np.sum(probs), 1)  # sanity check
                dist = compress_distribution(
                    vals, self.dist_compression_size, inp_probs=probs
                )
                self.diff_to_dist[self.iteration_num][diff] = ApproximatedDistribution(
                    distribution=dist
                )

        bar = tqdm(
            total=len(diffs) * len(self.attack_strings),
            desc=f"Iteration: {self.iteration_num}b",
        )

        for attack_string in self.attack_strings:
            for diff in diffs:
                bar.update(1)
                if diff not in self.values[self.iteration_num]:
                    self.values[self.iteration_num][diff] = {}
                base_dist = self.diff_to_dist[self.iteration_num][diff]
                before, _ = attack_string.attack_string.split(".")
                trees = self.load_trees(attack_string)
                reset_tree(trees)
                cut_printer(trees)
                delete_single_choices(trees)
                simplify_trees(trees)
                viable_slots = [
                    slot for slot, node in trees.items() if node is not None
                ]
                if viable_slots:
                    min_slot = min(viable_slots)
                    tree = trees[min_slot]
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



                    before_ = before[len(before) - (SLOTS_PER_EPOCH - min_slot):]
                    ats_int = np.uint32(int(before_.replace("A", "0").replace("H", "1")[::-1], 2))
                    exp_val = value_function(
                        ats_int,
                        vec_slots,
                        vec_printer_slots,
                        vec_to_start,
                        connection_offset,
                        edge_node,
                        edge_printer_lens,
                        edge_printers,
                        distribution=base_dist.distribution,
                        use_sac=not self.slot_capture,
                    )
                    
                    self.values[self.iteration_num][diff][attack_string] = exp_val

                else:
                    base_exp = base_dist.expected_value()
                    self.values[self.iteration_num][diff][attack_string] = base_exp

        all_vals = [
            v
            for entries in self.values[self.iteration_num].values()
            for v in entries.values()
        ]
        mean = sum(all_vals) / len(all_vals)
        for diff in diffs:
            self.values[self.iteration_num][diff] = {
                attack_string: value - mean
                for attack_string, value in self.values[self.iteration_num][
                    diff
                ].items()
            }
        self.iteration_num += 1

    def value_iterate(self, until: int) -> None:
        while self.iteration_num <= until:
            self.iteration()

            self.save_safe()


def main():
    value_iteration = ValueIteration(
        size_postfix=15,
        epoch_sample_size=4_000,
        votes_sample=5_000,
        number_of_adv_validators=int(1_000_000 * 0.25),
        number_of_validators=1_000_000,
        dist_compression_size=8,
        diff_cluster_size=2,
        slot_capture=True,
    )
    value_iteration.value_iterate(10)
    # rand_as = value_iteration.attack_strings[10]
    # print(f"{rand_as=}")
    # print(value_iteration.values[3][min(value_iteration.values[3])][rand_as])
    # print(value_iteration.values[14])


if __name__ == "__main__":
    main()

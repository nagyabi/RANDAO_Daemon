from dataclasses import dataclass, field
import json
import math
import os
import pickle
import time
from typing import Any, Callable
from frozendict import frozendict
from matplotlib import pyplot as plt
import numpy as np
import torch
from tqdm import tqdm
from ai.base import BaseTask, DiffTask
from ai.eval import best_model, best_model_with_name, load_model
from mdp.distribution import ApproximatedDistribution, DistInterpolation, max_dists
from mdp.evaluate import evaluate, evaluate_fast
from mdp.utils import all_known, epoch_string, epoch_string_parallel
from simulation.action_transformer import ActionTransformer
from simulation.votes import IVotes, SingularVotes, VoteSimulator
from tree.tree import cut_printer, delete_single_choices, generate_tree, reset_tree, simplify_trees, union_tree
from tree.utils import BaseNode, EvalEntry, Slot
from utils import CACHE_FOLDER, DATASET_FOLDER, SLOTS_PER_EPOCH, get_commit_and_parents, path_format, read_depracated
from simulation.engine import Engine

import torch


DIST_LEN = 128
SAMPLE_NUM_FOR_ELEMENTS = 1 << 22
MAX_CUDA = 1 << 20


@dataclass
class InferenceState:
    epoch_e: str
    votes_e: list[float]
    epoch_e_plus_one: str
    votes_e_plus_one: list[float]
    rounds: int
    measurements: list[int] = field(default_factory=list)
    sacrifices: list[int] = field(default_factory=list)
    
    def __save(self, filename: str) -> None:
        with open(filename, "w") as f:
            json.dump({
                "epoch_e": self.epoch_e,
                "votes_e": self.votes_e,
                "epoch_e_plus_one": self.epoch_e_plus_one,
                "votes_e_plus_one": self.votes_e_plus_one,
                "rounds": self.rounds,
                "measurements": self.measurements,
                "sacrifices": self.sacrifices,
            }, f)
    
    def save(self, filename: str) -> None:
        try:
            self.__save(filename)
        except KeyboardInterrupt as kb:
            self.__save(filename)
            raise kb
    
    @staticmethod
    def load(filename: str) -> "InferenceState":
        with open(filename, "r") as f:
            return InferenceState(
                **json.load(f)
            )

def generate_data(model_base, alpha: float, size_postfix: int, batch_size: int, diff_value: float, N: int, votes: IVotes, device: torch.device | str):
    all_votes = votes.parallel_torch(N, device)
    all_epoch_strings = epoch_string_parallel(N, alpha, device)
    b = 0
    preds: list[torch.Tensor] = []
    while b < N:
        cpred = model_base(all_epoch_strings[b:b+batch_size,-size_postfix:], all_votes[b:b+batch_size,-size_postfix:])
        preds.append(cpred)
        b += batch_size
    
    values = torch.cat(preds) + torch.sum(all_epoch_strings, dim=1) + all_epoch_strings[:, 0] * diff_value
    values_arr = values.detach().cpu().numpy()
    return values_arr, all_epoch_strings, all_votes

def infer(
    number_of_validators: int,
    number_of_adv_validators: int,
    splitting: bool,
    realistic_votes: bool,
    dataset: str,
    diff_clusters: int,
    size_postfix: int,
    num_rounds: int,
    votes_sample: int,
    deprecated_commits: list[str],
    cache: bool,
    understand_in_minutes: bool = False,
) -> tuple[float, int]:
    dist_len = 8
    alpha = number_of_adv_validators / number_of_validators
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")        

    diff_model_entry = best_model(
        number_of_adv_validators=number_of_adv_validators,
        number_of_validators=number_of_validators,
        splitting=splitting,
        realistic_votes=realistic_votes,
        variant=DiffTask(diff_clusters),
        dataset_name=dataset,
        depracated_commits=deprecated_commits,
    )
    diff_model = load_model(
        path=diff_model_entry.path,
        input_size=size_postfix,
        device=device,
        variant=DiffTask(diff_clusters),
    ).eval()
    base_entry = best_model(
        number_of_adv_validators=number_of_adv_validators,
        number_of_validators=number_of_validators,
        splitting=splitting,
        realistic_votes=realistic_votes,
        variant=BaseTask(),
        dataset_name=dataset,
        depracated_commits=deprecated_commits,
    )
    print(f"base: {base_entry.name}")
    print(f"epoch: {base_entry.epoch}")
    model_base = load_model(
        path=base_entry.path,
        input_size=size_postfix,
        device=device,
        variant=BaseTask(),
    ).eval()
    votes: IVotes
    if realistic_votes:
        votes = VoteSimulator(
            num_of_all=number_of_validators,
            num_of_adv=number_of_adv_validators,
        )
    else:
        votes = SingularVotes(alpha=number_of_adv_validators / number_of_validators)
    votes.grind(votes_sample)

    dataset_path = dist_path = os.path.join(
        DATASET_FOLDER,
        path_format(adv=number_of_adv_validators, all_vals=number_of_validators, splitting=splitting, realistic_votes=realistic_votes),
        dataset,
    )

    dist_path = os.path.join(
        dataset_path,
        "dist.pkl",
    )
    with open(dist_path, "rb") as f:
        all_dist: dict[int, ApproximatedDistribution] = pickle.load(f)
    diff_values_path = os.path.join(dataset_path, "diff_values.pkl")
    with open(diff_values_path, "rb") as f:
        diff_values: list[float] = pickle.load(f)
    
    M = DIST_LEN * SAMPLE_NUM_FOR_ELEMENTS
    
    
    true_dists: list[ApproximatedDistribution] = []
    for diff, diff_value in enumerate(diff_values):
        collected: list[np.ndarray] = []
        s = 0
        
        bar = tqdm(
            total=math.ceil(M / MAX_CUDA),
            desc=f"Data generation",
        )
        while s < M:
            coll, _, _ =  generate_data(model_base, alpha, size_postfix, 1024, diff_value, min(M - s, MAX_CUDA), votes, device) # data hygene
            collected.append(coll)
            s += len(coll)
            bar.update(1)
        bar.close()
        synthetic_values = np.concatenate(collected)
        sorted_arr = np.sort(synthetic_values)
        dist = np.zeros(DIST_LEN, dtype=np.float64)
        
        for chunk in range(DIST_LEN):
            dist[chunk] = np.average(sorted_arr[chunk * SAMPLE_NUM_FOR_ELEMENTS: (chunk + 1) * SAMPLE_NUM_FOR_ELEMENTS])
            
        true_dists.append(ApproximatedDistribution(dist))
    
    base_interpolations = {
        diff: DistInterpolation(dist.distribution) for diff, dist in enumerate(true_dists)
    }
    
    refresh: Callable[[int | float], int | float]
    until: Callable[[int | float], bool]
    
    serialized = {
        "number_of_validators": number_of_validators,
        "number_of_adv_validators": number_of_adv_validators,
        "splitting": splitting,
        "realistic_votes": realistic_votes,
        "dataset": dataset,
        "diff_clusters": diff_clusters,
        "size_postfix": size_postfix,
    }
    
    cache_file: str | None = None
    inference_state = InferenceState(
        epoch_e = epoch_string(alpha),
        votes_e = votes(),
        epoch_e_plus_one = epoch_string(alpha),
        votes_e_plus_one = votes(),
        rounds = 0,
    )
    assert np.isclose(sum(inference_state.votes_e), SLOTS_PER_EPOCH * alpha)
    if cache:
        folder = os.path.join(
            CACHE_FOLDER,
            "inference",
            path_format(adv=number_of_adv_validators, all_vals=number_of_validators, splitting=splitting, realistic_votes=realistic_votes)
        )
        os.makedirs(folder, exist_ok=True)
        indexing_file = os.path.join(folder, "index.json")
        index_data: list[dict[str, Any]] = []
        if os.path.exists(indexing_file):
            with open(indexing_file, "r") as f:
                index_data = json.load(f)
        
        matching = [entry for entry in index_data
                    if all([value == entry[key] for key, value in serialized.items()])]
        
        if matching:
            cache_file = os.path.join(folder, f"{matching[0]['index']}.json")
            inference_state = InferenceState.load(cache_file)
        else:
            indices = [-1] + [entry["index"] for entry in matching]
            new_index = max(indices) + 1
            serialized["index"] = new_index
            index_data.append(serialized)
            cache_file = os.path.join(folder, f"{new_index}.json")
            with open(indexing_file, "w") as f:
                json.dump(index_data, f)
    
    if understand_in_minutes:
        start = time.perf_counter()
        refresh = lambda i: time.perf_counter()
        until = lambda i: i < start + 60 * num_rounds
        i = start
        bar = tqdm(desc="Infer (%)", total=100)
        def update_bar(i: int | float):
            perc = int((i - start) / 60 / num_rounds * 100)
            if bar.n != perc:
                bar.n = perc
                bar.refresh()
    else:
        refresh = lambda i: i + 1
        until = lambda i: i < num_rounds
        i = 0
        bar = tqdm(desc="Infer", total=num_rounds)
        def update_bar(i: int | float):
            bar.update(1)
    
    while until(i):
        if cache_file is not None:
            inference_state.save(cache_file)
        attack_string = inference_state.epoch_e[-size_postfix:] + "." + inference_state.epoch_e_plus_one[0]
        alphas = inference_state.votes_e[-size_postfix:]
        trees: dict[int, BaseNode[EvalEntry[ApproximatedDistribution]] | None] = generate_tree(
            attack_string, alphas=alphas, splitting=splitting,
        )

        union_tree(trees)
        delete_single_choices(trees)
        simplify_trees(trees)
        cut_printer(trees)
        if all(tree is None for tree in trees.values()):
            inference_state.measurements.append(inference_state.epoch_e.count("A"))
            inference_state.sacrifices.append(0)
            inference_state.epoch_e, inference_state.votes_e = inference_state.epoch_e_plus_one, inference_state.votes_e_plus_one
            inference_state.epoch_e_plus_one, inference_state.votes_e_plus_one = (epoch_string(alpha), votes())
            inference_state.rounds += 1
            i = refresh(i)
            update_bar(i)
            continue
        min_slot = min([slot for slot, tree in trees.items() if tree is not None])
        before, after = attack_string.split(".")
        l_bef = len(before)

        engine = Engine(
            base_head_slot=min_slot - 1,
            slot=Slot(min_slot, phase=0),
            slot_to_alphas=frozendict(
                {
                    slot: vote
                    for slot, vote in enumerate(inference_state.votes_e[min_slot:], start=min_slot)
                }
            ),
            slot_to_owner=frozendict(
                {
                    slot: owner
                    for slot, owner in enumerate(
                        before[min_slot - (SLOTS_PER_EPOCH - l_bef) :] + after, start=min_slot
                    )
                }
            ),
            blocks=frozendict(),
            remaining_votes=frozendict(
                {
                    slot: vote
                    for slot, vote in enumerate(inference_state.votes_e[min_slot:], start=min_slot)
                }
            ),
        )
        transformer = ActionTransformer(
            base_slot=min_slot - 1,
            slot=min_slot,
            alphas=(inference_state.votes_e[min_slot:]),
            attack_string=before[min_slot - (SLOTS_PER_EPOCH - l_bef) :] + "." + after,
        )

        def sacrifice(printer: str) -> int:
            assert len(printer) == l_bef
            return sum([a == "A" and p == "N" for a, p in zip(before, printer)])

        def sacrifice_allow(printer: str) -> int:
            assert len(printer) <= l_bef
            return sum([a == "A" and p == "N" for a, p in zip(before[::-1], printer[::-1])])

        slot_0 = SLOTS_PER_EPOCH - l_bef
        general_prefix = "C" * (min_slot - slot_0)

        knowledge: dict[str, tuple[str, list[float]]] = {}
        indexes: dict[str, float] = {}
        
        def eval_data(data: EvalEntry[ApproximatedDistribution], printer: str) -> float:
            max_knowns: list[float] = [DistInterpolation(dist.distribution).f(indexes[printer + pr]) for pr, dist in data.distributions.items()]
            return max(max_knowns + [data.const_min])
        
        tree = trees[min_slot]
        assert tree is not None

        printer = general_prefix

        bin_e_plus_one = torch.tensor(
            [1 if ch == "A" else 0 for ch in inference_state.epoch_e_plus_one][-size_postfix:]
        ).to(device)
        tensor_votes_e_plus_one = torch.tensor(inference_state.votes_e_plus_one[-size_postfix:]).to(
            device
        )
        diff = torch.argmax(
            diff_model(bin_e_plus_one, tensor_votes_e_plus_one)
        ).item()
        
        reset_tree(trees)
        
        evaluate_fast(
            attack_string=attack_string,
            trees=trees,
            base_dist=true_dists[diff],
            node=tree,
            sacrifice_func=None,
        )
        
        #def quant(val: float, distribution: ApproximatedDistribution) -> float:
        #    

        while not tree.reduced:
            needs_knowledge = all_known(
                before, printer, tree.slot.num + tree.slot.phase, slot_0
            )

            needs_knowledge -= set(knowledge)
            bin_arr = []
            votes_arr = []
            for new_knowledge in needs_knowledge:
                knowledge[new_knowledge] = (epoch_string(alpha), votes())
                # val = knowledge[new_knowledge][0].count("C")
                bin_arr.append(
                    [1 if ch == "A" else 0 for ch in knowledge[new_knowledge][0]][
                        -size_postfix:
                    ]
                )
                votes_arr.append(knowledge[new_knowledge][1][-size_postfix:])

            bin_arr = torch.tensor(bin_arr).to(device)
            votes_arr = torch.tensor(votes_arr).to(device)
            
            if len(bin_arr):
                predicted = model_base(bin_arr, votes_arr)

                for pred, new_knowledge in zip(predicted, needs_knowledge):
                    val = knowledge[new_knowledge][0].count("A")

                    indexes[new_knowledge] = float(base_interpolations[diff].f_inv(
                        val
                        + float(pred)
                        + (
                            diff_values[diff]
                            if knowledge[new_knowledge][0][0] == "A"
                            else 0
                        )
                        # - sacrifice(new_knowledge)
                    ))
            

            best_link = max(tree.links, key=lambda link: eval_data(link.data[""], printer[:l_bef]))
            actions = best_link.actions
            transformer.append(actions)

            printer = (printer + best_link.printer)[:l_bef]
            tree = best_link.node
            try:
                while transformer.slot < min(tree.slot, Slot(SLOTS_PER_EPOCH, 1)):
                    propose_actions, vote_actions = transformer.progress()
                    engine = engine.progress(propose_actions, vote_actions)
            except Exception as e:
                print()
                print()
                print(f"Error in {attack_string} - {inference_state.votes_e}")
                print()
                print() 
                raise e
            
        sac = sacrifice(printer)
        reward = inference_state.epoch_e.count("A") - sac
        inference_state.measurements.append(reward)
        inference_state.sacrifices.append(sac)

        while transformer.slot < Slot(SLOTS_PER_EPOCH, 1):
            propose_actions, vote_actions = transformer.progress()
            engine = engine.progress(propose_actions, vote_actions)

        heads = engine.head()
        assert len(heads) == 1
        head = heads[0]
        canonicals: set[int] = set()
        while head != min_slot - 1:
            canonicals.add(head)
            head = engine.blocks[head].parent_slot

        engine_reward = inference_state.epoch_e[:min_slot].count("A") + len(
            [c for c in canonicals if c < SLOTS_PER_EPOCH and inference_state.epoch_e[c] == "A"]
        )
        assert engine_reward == reward

        inference_state.epoch_e = inference_state.epoch_e_plus_one
        inference_state.votes_e = inference_state.votes_e_plus_one
        if printer in knowledge:
            inference_state.epoch_e_plus_one, inference_state.votes_e_plus_one = knowledge[printer]
        else:
            inference_state.epoch_e_plus_one, inference_state.votes_e_plus_one = (epoch_string(alpha), votes())
        
        inference_state.rounds += 1
        i = refresh(i)
        update_bar(i)
    
    if not understand_in_minutes:
        assert len(inference_state.measurements) == num_rounds
        assert len(inference_state.sacrifices) == num_rounds
    return sum(inference_state.measurements) / len(inference_state.measurements), inference_state.rounds


def infer_slot_capture(
    number_of_validators: int,
    number_of_adv_validators: int,
    splitting: bool,
    realistic_votes: bool,
    dataset: str,
    diff_clusters: int,
    size_postfix: int,
    warmup_rounds: int,
    votes_sample: int,
    deprecated_commits: list[str],
    num_rounds: int,
) -> float:

    dist_len = 8
    alpha = number_of_adv_validators / number_of_validators
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    diff_model_entry = best_model(
        number_of_adv_validators=number_of_adv_validators,
        number_of_validators=number_of_validators,
        splitting=splitting,
        realistic_votes=realistic_votes,
        variant=DiffTask(diff_clusters),
        dataset_name=dataset,
        depracated_commits=deprecated_commits,
    )
    diff_model = load_model(
        path=diff_model_entry.path,
        input_size=size_postfix,
        device=device,
        variant=DiffTask(diff_clusters),
    ).eval()
    base_entry = best_model(
        number_of_adv_validators=number_of_adv_validators,
        number_of_validators=number_of_validators,
        splitting=splitting,
        realistic_votes=realistic_votes,
        variant=BaseTask(),
        dataset_name=dataset,
        depracated_commits=deprecated_commits,
    )
    print(f"base: {base_entry.name}")
    print(f"epoch: {base_entry.epoch}")
    model_base = load_model(
        path=base_entry.path,
        input_size=size_postfix,
        device=device,
        variant=BaseTask(),
    ).eval()
    votes: IVotes
    if realistic_votes:
        votes = VoteSimulator(
            num_of_all=number_of_validators,
            num_of_adv=number_of_adv_validators,
        )
    else:
        votes = SingularVotes(alpha=number_of_adv_validators / number_of_validators)
    votes.grind(votes_sample)
    epoch_e = epoch_string(alpha)

    dataset_path = dist_path = os.path.join(
        DATASET_FOLDER,
        path_format(adv=number_of_adv_validators, all_vals=number_of_validators, splitting=splitting, realistic_votes=realistic_votes),
        dataset,
    )

    dist_path = os.path.join(
        dataset_path,
        "dist.pkl",
    )
    with open(dist_path, "rb") as f:
        all_dist: dict[int, ApproximatedDistribution] = pickle.load(f)
    diff_values_path = os.path.join(dataset_path, "diff_values.pkl")
    with open(diff_values_path, "rb") as f:
        diff_values: list[float] = pickle.load(f)

    def eval_data(data: EvalEntry[ApproximatedDistribution]) -> float:
        if not data.distributions:
            return data.const_min
        distr = max_dists(list(data.distributions.values()))
        return distr.max_const(data.const_min).expected_value()

    measurements: list[int] = []

    for r in tqdm(range(num_rounds)):
        votes_e = votes()
        assert np.isclose(sum(votes_e), SLOTS_PER_EPOCH * alpha)
        epoch_e_plus_one = epoch_string(alpha)
        votes_e_plus_one = votes()

        # generator = np.random.default_rng(seed=0)

        # sacrifices: list[int] = []
        for i in range(warmup_rounds):
            attack_string = epoch_e[-size_postfix:] + "." + epoch_e_plus_one[0]
            alphas = votes_e[-size_postfix:]
            trees: dict[int, BaseNode[EvalEntry[ApproximatedDistribution]] | None] = generate_tree(
                attack_string, alphas=alphas, splitting=splitting,
            )

            union_tree(trees)
            delete_single_choices(trees)
            simplify_trees(trees)
            print("CUTTING...")
            cut_printer(trees)
            print("CUTTING DONE...")
            
            if all(tree is None for tree in trees.values()):
                epoch_e, votes_e = epoch_e_plus_one, votes_e_plus_one
                epoch_e_plus_one, votes_e_plus_one = (epoch_string(alpha), votes())
                # easurements.append(epoch_e.count("A"))
                # sacrifices.append(0)
                continue
            min_slot = min([slot for slot, tree in trees.items() if tree is not None])
            before, after = attack_string.split(".")
            l_bef = len(before)

            engine = Engine(
                base_head_slot=min_slot - 1,
                slot=Slot(min_slot, phase=0),
                slot_to_alphas=frozendict(
                    {
                        slot: vote
                        for slot, vote in enumerate(votes_e[min_slot:], start=min_slot)
                    }
                ),
                slot_to_owner=frozendict(
                    {
                        slot: owner
                        for slot, owner in enumerate(
                            before[min_slot - (SLOTS_PER_EPOCH - l_bef) :] + after, start=min_slot
                        )
                    }
                ),
                blocks=frozendict(),
                remaining_votes=frozendict(
                    {
                        slot: vote
                        for slot, vote in enumerate(votes_e[min_slot:], start=min_slot)
                    }
                ),
            )
            transformer = ActionTransformer(
                base_slot=min_slot - 1,
                slot=min_slot,
                alphas=(votes_e[min_slot:]),
                attack_string=before[min_slot - (SLOTS_PER_EPOCH - l_bef) :] + "." + after,
            )

            slot_0 = SLOTS_PER_EPOCH - l_bef
            general_prefix = "C" * (min_slot - slot_0)

            knowledge: dict[str, tuple[str, list[float]]] = {}
            evaled_knowledge: dict[str, ApproximatedDistribution] = {}
            tree = trees[min_slot]
            assert tree is not None

            printer = general_prefix

            bin_e_plus_one = torch.tensor(
                [1 if ch == "A" else 0 for ch in epoch_e_plus_one][-size_postfix:]
            ).to(device)
            tensor_votes_e_plus_one = torch.tensor(votes_e_plus_one[-size_postfix:]).to(
                device
            )

            while not tree.reduced:
                needs_knowledge = all_known(
                    before, printer, tree.slot.num + tree.slot.phase, slot_0
                )

                needs_knowledge -= set(knowledge)
                bin_arr = []
                votes_arr = []
                for new_knowledge in needs_knowledge:
                    knowledge[new_knowledge] = (epoch_string(alpha), votes())
                    # val = knowledge[new_knowledge][0].count("C")
                    bin_arr.append(
                        [1 if ch == "A" else 0 for ch in knowledge[new_knowledge][0]][
                            -size_postfix:
                        ]
                    )
                    votes_arr.append(knowledge[new_knowledge][1][-size_postfix:])

                bin_arr = torch.tensor(bin_arr).to(device)
                votes_arr = torch.tensor(votes_arr).to(device)
                diff = torch.argmax(
                    diff_model(bin_e_plus_one, tensor_votes_e_plus_one)
                ).item()
                if len(bin_arr):
                    predicted = model_base(bin_arr, votes_arr)

                    for pred, new_knowledge in zip(predicted, needs_knowledge):
                        # val = knowledge[new_knowledge][0].count("A")

                        if i < warmup_rounds - 2:
                            val = float(pred) + (
                                diff_values[diff]
                                if knowledge[new_knowledge][0][0] == "A"
                                else 0
                            )
                        else:
                            val = (
                                float("inf")
                                if knowledge[new_knowledge][0][0] == "A"
                                else 0.0
                            )

                        evaled_knowledge[new_knowledge] = ApproximatedDistribution(
                            np.array(
                                [val] * dist_len,
                                dtype=np.float64,
                            )
                        )  #

                def dists(state: str):
                    return (
                        evaled_knowledge[state[:l_bef]]
                        if state[:l_bef] in knowledge
                        else all_dist[diff]
                    )

                evaluate(
                    attack_string=attack_string,
                    trees=trees,
                    base_dist=dists,
                    node=tree,
                    printers=frozenset({printer}),
                    sacrifice_func=lambda _: 0,
                )

                best_link = max(
                    tree.links, key=lambda link: eval_data(link.data[printer])
                )
                actions = best_link.actions
                transformer.append(actions)

                printer = (printer + best_link.printer)[:l_bef]
                tree = best_link.node
                try:
                    while transformer.slot < min(tree.slot, Slot(SLOTS_PER_EPOCH, 1)):
                        propose_actions, vote_actions = transformer.progress()
                        engine = engine.progress(propose_actions, vote_actions)
                except Exception as e:
                    print()
                    print()
                    print(f"Error in {attack_string} - {votes_e}")
                    print()
                    print()
                    raise e
                reset_tree(trees)

            # sac = sacrifice(printer)
            # reward = epoch_e.count("A") - sac
            # measurements.append(reward)
            # sacrifices.append(sac)

            while transformer.slot < Slot(SLOTS_PER_EPOCH, 1):
                propose_actions, vote_actions = transformer.progress()
                engine = engine.progress(propose_actions, vote_actions)

            heads = engine.head()
            assert len(heads) == 1
            head = heads[0]
            canonicals: set[int] = set()
            while head != min_slot - 1:
                canonicals.add(head)
                head = engine.blocks[head].parent_slot

            engine_reward = epoch_e[:min_slot].count("A") + len(
                [c for c in canonicals if c < SLOTS_PER_EPOCH and epoch_e[c] == "A"]
            )
            # assert engine_reward == reward

            epoch_e = epoch_e_plus_one
            votes_e = votes_e_plus_one
            if printer in knowledge:
                epoch_e_plus_one, votes_e_plus_one = knowledge[printer]
            else:
                epoch_e_plus_one, votes_e_plus_one = (epoch_string(alpha), votes())

        measurements.append(int(epoch_e_plus_one[0] == "A"))
        if r % 2000 == 0:
            print(
                sum(measurements) / len(measurements),
                # "-",
                # sum(sacrifices) / len(sacrifices),
            )
        # assert len(measurements) == warmup_rounds
        # assert len(sacrifices) == warmup_rounds
    return sum(measurements) / len(measurements)


if __name__ == "__main__":
    deprecated_commits = get_commit_and_parents(
        read_depracated(),
    )

    res = infer_slot_capture(
        number_of_validators=1_000_000,
        number_of_adv_validators=int(0.25 * 1_000_000),
        splitting=True,
        realistic_votes=True,
        dataset="fifa3",
        diff_clusters=2,
        size_postfix=15,
        num_rounds=400000,
        deprecated_commits=deprecated_commits,
        votes_sample=5000,
        warmup_rounds=30,
        # warmup_rounds=10,
    )
    print(f"{res=}")

import os
import pickle
import numpy as np
import torch
from tqdm import tqdm
from ai.base import BaseTask, ValueTask
from ai.eval import best_model, load_model
from mdp.distribution import ApproximatedDistribution, binom_compressed, max_dists
from mdp.evaluate import evaluate
from mdp.utils import all_known, epoch_string
from mdp.value_iteration import AttackStringVotes
from simulation.votes import VoteSimulator
from tree.tree import generate_tree, reset_tree, union_tree
from tree.utils import BaseNode, EvalEntry
from utils import CACHE_FOLDER, get_cache_folder, read_depracated


def experiment():
    alpha = 0.4301
    dist_len = 8
    number_of_adv_validators = int(1_000_000 * alpha)
    number_of_validators = 1_000_000

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    value_A_entry = best_model(
        number_of_adv_validators=number_of_adv_validators,
        number_of_validators=number_of_validators,
        variant=ValueTask(0, "A"),
    )
    model_A = load_model(
        path=value_A_entry.path,
        input_size=15,
        device=device,
        variant=ValueTask(0, "A"),
    ).eval()
    value_H_entry = best_model(
        number_of_adv_validators=number_of_adv_validators,
        number_of_validators=number_of_validators,
        variant=ValueTask(0, "H"),
    )
    model_H = load_model(
        path=value_H_entry.path,
        input_size=15,
        device=device,
        variant=ValueTask(0, "H"),
    ).eval()
    base_entry = best_model(
        number_of_adv_validators=number_of_adv_validators,
        number_of_validators=number_of_validators,
        variant=BaseTask(),
    )
    model_base = load_model(
        path=base_entry.path,
        input_size=15,
        device=device,
        variant=BaseTask(),
    ).eval()
    votes = VoteSimulator(
        num_of_all=number_of_validators,
        num_of_adv=number_of_adv_validators,
    )
    votes.grind(5_000)
    epoch_e = epoch_string(alpha)
    votes_e = votes()
    epoch_e_plus_one = epoch_string(alpha)
    votes_e_plus_one = votes()

    # hacky way to extract smallest
    folder = os.path.join(
        CACHE_FOLDER,
        "value_iteration",
        f"adv={number_of_adv_validators},"
        f"all={number_of_validators},"
        f"size={15},"
        f"sample={1_000},"
        f"distsize={dist_len},"
        f"clusters={4}",
    )
    cache_folder = get_cache_folder(read_depracated(), folder)
    cache_file = os.path.join(cache_folder, "values.pkl")
    end_string_to_diff: dict[int, dict[AttackStringVotes, float]]
    with open(cache_file, "rb") as f:
        (
            _,
            _,
            _,
            end_string_to_diff,
            _,
            _,
        ) = pickle.load(f)
    min_diff = min([v for entry in end_string_to_diff.values() for v in entry.values()])
    base_dist = binom_compressed(alpha, dist_len, diff=min_diff)
    
    def sacrifice(printer: str) -> int:
        assert len(printer) >= l_bef
        return sum([a == "A" and p == "N" for a, p in zip(before, printer)])

    def eval_data(data: EvalEntry[ApproximatedDistribution]) -> float:
        if not data.distributions:
            return data.const_min
        distr = max_dists(list(data.distributions.values()))
        return distr.max_const(data.const_min).expected_value()
    
    # generator = np.random.default_rng(seed=0)
    measurements: list[int] = []
    for i in tqdm(range(1000)):
        attack_string = epoch_e[-15:] + "." + epoch_e_plus_one[0]
        alphas = votes_e[-15:]
        trees: dict[int, BaseNode[ApproximatedDistribution] | None] = generate_tree(
            attack_string, alphas=alphas
        )

        union_tree(trees)
        if all(tree is None for tree in trees.values()):
            epoch_e, votes_e = epoch_e_plus_one, votes_e_plus_one
            epoch_e_plus_one, votes_e_plus_one = (epoch_string(alpha), votes())
            continue
        min_slot = min([slot for slot, tree in trees.items() if tree is not None])
        before, after = attack_string.split(".")
        l_bef = len(before)
        slot_0 = 32 - l_bef
        general_prefix = "C" * (min_slot - slot_0)

        knowledge: dict[str, tuple[str, list[float]]] = {}
        evaled_knowledge: dict[str, ApproximatedDistribution] = {}
        tree = trees[min_slot]
        assert tree is not None
        
        printer = general_prefix
        while not tree.reduced:
            needs_knowledge = all_known(
                before, printer, tree.slot.num + tree.slot.phase, slot_0
            )

            needs_knowledge -= set(knowledge)
            bin_arr = []
            votes_arr = []
            for new_knowledge in needs_knowledge:
                knowledge[new_knowledge] = (epoch_string(alpha), votes())
                #val = knowledge[new_knowledge][0].count("C")
                bin_arr.append(
                    [1 if ch == "A" else 0 for ch in knowledge[new_knowledge][0]][-15:]
                )
                votes_arr.append(
                    knowledge[new_knowledge][1][-15:]
                )
            
            bin_arr = torch.tensor(bin_arr).cuda()
            votes_arr = torch.tensor(votes_arr).cuda()
            if len(bin_arr):
                predicted = model_base(bin_arr, votes_arr)
                for pred, new_knowledge in zip(predicted, needs_knowledge):
                    val = knowledge[new_knowledge][0].count("C")
                    
                
                    evaled_knowledge[new_knowledge] = ApproximatedDistribution(np.array([val + float(pred)] * dist_len, dtype=np.float64))

            def dists(state: str):
                return (
                    evaled_knowledge[state[:l_bef]]
                    if state[:l_bef] in knowledge
                    else base_dist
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

        
        measurements.append(epoch_e.count("A") - sacrifice(printer))
        epoch_e = epoch_e_plus_one
        votes_e = votes_e_plus_one
        if printer in knowledge:   
            epoch_e_plus_one, votes_e_plus_one = knowledge[printer]
        else:
            epoch_e_plus_one, votes_e_plus_one = (epoch_string(alpha), votes())
        if i % 10 == 0:
            print(sum(measurements) / len(measurements))
    print(sum(measurements) / len(measurements))

if __name__ == "__main__":
    experiment()

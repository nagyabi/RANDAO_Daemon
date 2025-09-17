import os
import pickle
from frozendict import frozendict
import numpy as np
import torch
from tqdm import tqdm
from ai.base import BaseTask, DiffTask, ValueTask
from ai.eval import best_model, best_model_with_name, load_model
from mdp.distribution import ApproximatedDistribution, binom_compressed, max_dists
from mdp.evaluate import evaluate
from mdp.utils import all_known, epoch_string
from mdp.value_iteration import AttackStringVotes
from simulation.votes import VoteSimulator
from tree.tree import generate_tree, reset_tree, union_tree
from tree.utils import BaseNode, EvalEntry, Slot
from utils import CACHE_FOLDER, DATASET_FOLDER, get_cache_folder, read_depracated
from validation.engine import ActionTransformer, Engine


def experiment(
    alpha: float, model_name: str, dataset: str, diff_clusters: int, size_postfix: int
):

    dist_len = 8
    number_of_adv_validators = int(1_000_000 * alpha)
    number_of_validators = 1_000_000

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    value_models = {
        ValueTask(diff, after): load_model(
            path=best_model_with_name(
                model_name=model_name,
                number_of_adv_validators=number_of_adv_validators,
                number_of_validators=number_of_validators,
                variant=ValueTask(diff, after),
                dataset_name=dataset,
            ).path,
            input_size=size_postfix,
            device=device,
            variant=ValueTask(diff, after),
        ).eval()
        for diff in range(diff_clusters)
        for after in ["A", "H"]
    }

    diff_model_entry = best_model(
        number_of_adv_validators=number_of_adv_validators,
        number_of_validators=number_of_validators,
        variant=DiffTask(diff_clusters),
        dataset_name=dataset,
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
        variant=BaseTask(),
        dataset_name=dataset,
    )
    model_base = load_model(
        path=base_entry.path,
        input_size=size_postfix,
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

    dist_path = os.path.join(
        DATASET_FOLDER,
        f"adv={number_of_adv_validators},all={number_of_validators}",
        dataset,
        "dist.pkl",
    )
    with open(dist_path, "rb") as f:
        all_dist = pickle.load(f)
    base_dist = all_dist[0]

    def eval_data(data: EvalEntry[ApproximatedDistribution]) -> float:
        if not data.distributions:
            return data.const_min
        distr = max_dists(list(data.distributions.values()))
        return distr.max_const(data.const_min).expected_value()

    # generator = np.random.default_rng(seed=0)
    measurements: list[int] = []
    sacrifices: list[int] = []
    for i in tqdm(range(10000)):
        attack_string = epoch_e[-size_postfix:] + "." + epoch_e_plus_one[0]
        alphas = votes_e[-size_postfix:]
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
                        before[min_slot - (32 - l_bef) :] + after, start=min_slot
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
            attack_string=before[min_slot - (32 - l_bef) :] + "." + after,
        )

        def sacrifice(printer: str) -> int:
            assert len(printer) >= l_bef
            return sum([a == "A" and p == "N" for a, p in zip(before, printer)])

        slot_0 = 32 - l_bef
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
            if len(bin_arr):
                predicted = model_base(bin_arr, votes_arr)
                diffs = diff_model(bin_arr, votes_arr)
                for pred, diff, new_knowledge in zip(predicted, diffs, needs_knowledge):
                    val = knowledge[new_knowledge][0].count("A")
                    value_model = value_models[
                        ValueTask(int(torch.argmax(diff)), epoch_e_plus_one[0])
                    ]
                    add = value_model(bin_e_plus_one, tensor_votes_e_plus_one)
                    evaled_knowledge[new_knowledge] = ApproximatedDistribution(
                        np.array(
                            [val + float(pred) + float(add)] * dist_len,
                            dtype=np.float64,
                        )
                    )  #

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
            actions = best_link.actions
            transformer.append(actions)

            printer = (printer + best_link.printer)[:l_bef]
            tree = best_link.node
            try:
                while transformer.slot < min(tree.slot, Slot(32, 1)):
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

        sac = sacrifice(printer)
        reward = epoch_e.count("A") - sac
        measurements.append(reward)
        sacrifices.append(sac)

        while transformer.slot < Slot(32, 1):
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
            [c for c in canonicals if c < 32 and epoch_e[c] == "A"]
        )
        assert engine_reward == reward

        epoch_e = epoch_e_plus_one
        votes_e = votes_e_plus_one
        if printer in knowledge:
            epoch_e_plus_one, votes_e_plus_one = knowledge[printer]
        else:
            epoch_e_plus_one, votes_e_plus_one = (epoch_string(alpha), votes())
        if i % 10 == 0:
            print(
                sum(measurements) / len(measurements),
                "-",
                sum(sacrifices) / len(sacrifices),
            )
    print(sum(measurements) / len(measurements))


if __name__ == "__main__":
    experiment(
        alpha=0.3,
        model_name="laszlo",
        dataset="second",
        diff_clusters=3,
        size_postfix=15,
    )

from datetime import datetime
import json
import os
import pickle
import random
from typing import Any

from mdp.distribution import ApproximatedDistribution
from mdp.value_iteration import AttackStringVotes
from utils import (
    CACHE_FOLDER,
    DATASET_FOLDER,
    get_cache_folder,
    get_current_commit,
    read_depracated,
)


def split_data(
    dataset_name: str,
    size_postfix: int,
    epoch_sample_size: int,
    number_of_validators: int,
    number_of_adv_validators: int,
    dist_compression_size: int,
    diff_cluster_size: int,
    iteration: int,
    train_weight: float,
    val_weight: float,
):
    folder = os.path.join(
        CACHE_FOLDER,
        "value_iteration",
        f"adv={number_of_adv_validators},"
        f"all={number_of_validators},"
        f"size={size_postfix},"
        f"sample={epoch_sample_size},"
        f"distsize={dist_compression_size},"
        f"clusters={diff_cluster_size}",
    )
    cache_folder = get_cache_folder(read_depracated(), folder, write=False)
    if cache_folder is None:
        print("No value iteration found")
        return
    print(f"Got cache folder: {cache_folder}")
    parent, fold = os.path.split(cache_folder)
    cache_index = os.path.join(parent, "cache_index.json")
    commits: list[str]
    with open(cache_index, "r") as f:
        commits = json.load(f)[fold]
    values_path = os.path.join(cache_folder, "values.pkl")

    # Type hinting loaded objects
    base_strings: list[AttackStringVotes]
    attack_strings: list[AttackStringVotes]
    iteration_num: int
    end_string_to_diff: dict[int, dict[AttackStringVotes, float]]
    base_values: dict[int, dict[AttackStringVotes, float]]
    values: dict[int, dict[float, dict[AttackStringVotes, float]]]
    diff_to_dist: dict[int, dict[float, ApproximatedDistribution]]

    with open(values_path, "rb") as f:
        (
            base_strings,
            attack_strings,
            iteration_num,
            end_string_to_diff,
            base_values,
            values,
            diff_to_dist,
        ) = pickle.load(f)

    if iteration not in values:
        print(
            f"Iteration {iteration} not found in values. Biggest iteration is {max(values)}"
        )
        return

    # Postproc values
    ite_values = values[iteration]
    all_vals = [v for entry in ite_values.values() for v in entry.values()]
    mean = sum(all_vals) / len(all_vals)
    ite_values = {
        diff: {attack_string: v - mean for attack_string, v in entry.items()}
        for diff, entry in ite_values.items()
    }

    ite_base_values = base_values[iteration]
    mean = sum(ite_base_values.values()) / len(ite_base_values)
    ite_base_values = {
        attack_string: v - mean for attack_string, v in ite_base_values.items()
    }

    similar_dataset_folder = os.path.join(
        DATASET_FOLDER,
        f"adv={number_of_adv_validators},all={number_of_validators}",
    )
    dataset_folder = os.path.join(similar_dataset_folder, dataset_name)
    if os.path.exists(dataset_folder):
        print(f"Already exists folder {dataset_folder}")
        return
    os.makedirs(dataset_folder)

    # Indexing file for finding dataset quicker from further data
    indexing_path = os.path.join(similar_dataset_folder, "index.json")
    index_data: list[dict[str, Any]] = []
    if os.path.exists(indexing_path):
        with open(indexing_path, "r") as f:
            index_data = json.load(f)
    index_data.append(
        {
            "adv": number_of_adv_validators,
            "all": number_of_validators,
            "size": size_postfix,
            "sample": epoch_sample_size,
            "distsize": dist_compression_size,
            "clusters": diff_cluster_size,
            "name": dataset_name,
        }
    )
    with open(indexing_path, "w") as f:
        json.dump(index_data, f, indent=2)
    
    

    # Writing metadata
    now = datetime.now()
    formatted = now.strftime("%Y.%m.%d %H:%M")
    metadata_path = os.path.join(dataset_folder, "metadata.json")
    metadata = {
        "adv": number_of_adv_validators,
        "all": number_of_validators,
        "size": size_postfix,
        "sample": epoch_sample_size,
        "distsize": dist_compression_size,
        "clusters": diff_cluster_size,
        "name": dataset_name,
        "commit": get_current_commit(),
        "value_iteration_commits": commits,
        "time": formatted,
    }
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    # Splitting process
    # it will be based on base_strings, to create separate datasets for each type of data

    random.shuffle(base_strings)
    train_val = int(len(base_strings) * train_weight)
    val_test = int(len(base_strings) * (train_weight + val_weight))

    train = base_strings[:train_val]
    val = base_strings[train_val:val_test]
    test = base_strings[val_test:]

    train_folder = os.path.join(dataset_folder, "train")
    val_folder = os.path.join(dataset_folder, "val")
    test_folder = os.path.join(dataset_folder, "test")

    os.makedirs(train_folder)
    os.makedirs(val_folder)
    os.makedirs(test_folder)

    def convert_base_string(base_string: AttackStringVotes):
        attack_string = [1 if ch == "A" else 0 for ch in base_string.attack_string]
        return (attack_string, base_string.votes)

    def base_to_json(base_string: AttackStringVotes):
        value = ite_base_values[base_string]
        return [*convert_base_string(base_string), value]

    diffs = set(end_string_to_diff[iteration].values())
    diff_to_idx = {diff: i for i, diff in enumerate(diffs)}
    
    dist_path = os.path.join(dataset_folder, "dist.pkl")
    dist_formatted = {diff_to_idx[diff]: dist for diff, dist in diff_to_dist[iteration].items()}
    with open(dist_path, "wb") as f:
        pickle.dump(dist_formatted, f)

    def diff_to_json(base_string: AttackStringVotes):
        value = diff_to_idx[end_string_to_diff[iteration][base_string]]
        return [*convert_base_string(base_string), value]

    def value_to_json(attack_string: AttackStringVotes, diff: float):
        before, after = attack_string.attack_string.split(".")
        before = [1 if ch == "A" else 0 for ch in before]
        after = [1 if ch == "A" else 0 for ch in after]
        val = ite_values[diff][attack_string]
        return [after, diff_to_idx[diff], before, attack_string.votes, val]

    for folder, data in zip(
        [train_folder, val_folder, test_folder], [train, val, test]
    ):
        base_path = os.path.join(folder, "base.json")

        entries = []
        for base_string in data:
            entries.append(base_to_json(base_string))

        with open(base_path, "w") as f:
            json.dump(entries, f)

        diff_path = os.path.join(folder, "diff.json")

        entries = []
        for base_string in data:
            entries.append(diff_to_json(base_string))

        with open(diff_path, "w") as f:
            json.dump(entries, f)

        value_path = os.path.join(folder, "value.json")

        entries = []
        for diff in diff_to_idx:
            for base_string in data:
                attack_string = AttackStringVotes(
                    base_string.attack_string + ".H", base_string.votes
                )
                entries.append(value_to_json(attack_string, diff))
                attack_string = AttackStringVotes(
                    base_string.attack_string + ".A", base_string.votes
                )
                entries.append(value_to_json(attack_string, diff))

        with open(value_path, "w") as f:
            json.dump(entries, f)


if __name__ == "__main__":
    split_data(
        dataset_name="second",
        size_postfix=15,
        epoch_sample_size=1_000,
        number_of_adv_validators=int(1_000_000 * 0.4301),
        number_of_validators=1_000_000,
        dist_compression_size=8,
        diff_cluster_size=2,
        iteration=2,
        train_weight=0.7,
        val_weight=0.2,
    )

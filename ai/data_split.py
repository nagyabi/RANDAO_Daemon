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
    path_format,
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
    slot_capture: bool,
    splitting: bool,
    realistic_votes: bool,
):
    splitting_plus = ("" if splitting else ",splitting=False") + ("" if realistic_votes else ",realistic_votes=False")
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

    ite_values = values[iteration]
    ite_base_values = base_values[iteration]

    similar_dataset_folder = os.path.join(
        DATASET_FOLDER,
        path_format(adv=number_of_adv_validators, all_vals=number_of_validators, splitting=splitting, realistic_votes=realistic_votes),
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
            "slot_capture": slot_capture,
            "splitting": splitting,
            "realistic_votes": realistic_votes,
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
        "slot_capture": slot_capture,
        "splitting": splitting,
        "realistic_votes": realistic_votes,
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
        return (attack_string, [float(v) for v in base_string.votes])

    def base_to_json(base_string: AttackStringVotes):
        value = float(ite_base_values[base_string])
        return [*convert_base_string(base_string), value]

    diffs = set(end_string_to_diff[iteration].values())
    diff_to_idx = {diff: i for i, diff in enumerate(diffs)}

    dist_path = os.path.join(dataset_folder, "dist.pkl")
    dist_formatted = {
        diff_to_idx[diff]: dist for diff, dist in diff_to_dist[iteration].items()
    }
    with open(dist_path, "wb") as f:
        pickle.dump(dist_formatted, f)

    diff_values_path = os.path.join(dataset_folder, "diff_values.pkl")
    with open(diff_values_path, "wb") as f:
        pickle.dump(sorted(diffs), f)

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


def merge_datasets(
    dataset_name: str,
    adv_validators: list[int],
    number_of_validators: int,
    splitting: bool,
    realistic_votes: bool
):
    train, val, test = [], [], []
    for number_of_adv_validators in adv_validators:
        similar_dataset_folder = os.path.join(
            DATASET_FOLDER,
            path_format(adv=number_of_adv_validators, all_vals=number_of_validators, splitting=splitting, realistic_votes=realistic_votes),
        )
        dataset_folder = os.path.join(similar_dataset_folder, dataset_name)
        
        for name, container in zip(["train", "val", "test"], [train, val, test]):
            contained = []
            for fname in ["base.json", "diff.json", "value.json"]:
                with open(os.path.join(dataset_folder, name, fname), "r") as f:
                    contained.append(json.load(f))
            container.append(contained)
        
        

    similar_dataset_folder_final = os.path.join(
        DATASET_FOLDER,
        path_format(adv=-1, all_vals=number_of_validators, splitting=splitting, realistic_votes=realistic_votes),
    )
    dataset_folder_final = os.path.join(similar_dataset_folder_final, dataset_name)
    
    for name, container in zip(["train", "val", "test"], [train, val, test]):
        dir = os.path.join(dataset_folder_final, name)
        os.makedirs(dir)
        for i, fname in enumerate(["base.json", "diff.json", "value.json"]):
            with open(os.path.join(dir, fname), "w") as f:
                json.dump([e for array in container for e in array[i]], f)
    
    indexing_path = os.path.join(similar_dataset_folder_final, "index.json")
    index_data: list[dict[str, Any]] = []
    if os.path.exists(indexing_path):
        with open(indexing_path, "r") as f:
            index_data = json.load(f)
    index_data.append(
        {
            "adv": -1,
            "all": number_of_validators,
            "name": dataset_name,
            "slot_capture": False,
            "splitting": splitting,
            "realistic_votes": realistic_votes,
        }
    )
    with open(indexing_path, "w") as f:
        json.dump(index_data, f, indent=2)
    
            
if __name__ == "__main__":
    merge_datasets(
        dataset_name="empty",
        adv_validators=[
            50050,
            100050,
            150050,
            200050,
            250050,
            300050,
            350050,
            400050,
            450050,
        ],
        number_of_validators=1_000_000,
        splitting=False,
        realistic_votes=False,
    )

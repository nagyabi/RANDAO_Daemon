import argparse
from datetime import datetime
import json
import os
import pickle
from typing import Any


import yaml
from ai.eval import best_model
from ai.infer import infer, infer_slot_capture
from ai.train import train
from ai.base import BaseTask, DiffTask
from ai.data_split import split_data
from mdp.value_iteration import ValueIteration
from utils import DATASET_FOLDER, RUN_FOLDER, get_commit_and_parents, read_depracated


def pipeline(
    number_of_validators: int,
    number_of_adv_validators: int,
    size_postfix: int,
    epoch_sample_size: int,
    votes_sample: int,
    dist_compression_size: int,
    diff_cluster_size: int,
    tree_batching: int,
    iteration: int,
    dataset_name: str,
    train_weight: float,
    val_weight: float,
    model_name: str,
    train_rounds: int,
    batch_size: int,
    lr: float,
    weight_up_zero_class_options: list[float],
    epochs: int,
    save_every: int,
    infer_rounds: int,
    slot_capture: bool,
    warmup_rounds: int | None,
):
    value_iteration = ValueIteration(
        size_postfix=size_postfix,
        epoch_sample_size=epoch_sample_size,
        votes_sample=votes_sample,
        number_of_adv_validators=number_of_adv_validators,
        number_of_validators=number_of_validators,
        dist_compression_size=dist_compression_size,
        diff_cluster_size=diff_cluster_size,
        tree_batching=tree_batching,
        slot_capture=slot_capture,
    )
    value_iteration.value_iterate(iteration)
    similar_dataset_folder = os.path.join(
        DATASET_FOLDER,
        f"adv={number_of_adv_validators},all={number_of_validators}",
    )
    index_path = os.path.join(similar_dataset_folder, "index.json")
    indices: list[dict[str, Any]]
    if os.path.exists(index_path):
        with open(index_path, "r") as f:
            indices = json.load(f)
    indices = []
    if not any(
        [
            entry
            for entry in indices
            if entry["adv"] == number_of_adv_validators
            and entry["all"] == number_of_validators
            and entry["size"] == size_postfix
            and entry["sample"] == epoch_sample_size
            and entry["distsize"] == dist_compression_size
            and entry["clusters"] == diff_cluster_size
            and entry["name"] == dataset_name
            and entry["slot_capture"] == slot_capture
        ]
    ):
        split_data(
            dataset_name=dataset_name,
            size_postfix=size_postfix,
            epoch_sample_size=epoch_sample_size,
            number_of_validators=number_of_validators,
            number_of_adv_validators=number_of_adv_validators,
            dist_compression_size=dist_compression_size,
            diff_cluster_size=diff_cluster_size,
            iteration=iteration,
            train_weight=train_weight,
            val_weight=val_weight,
            slot_capture=slot_capture,
        )

    dataset_folder = os.path.join(similar_dataset_folder, dataset_name)
    diff_values_path = os.path.join(dataset_folder, "diff_values.pkl")
    with open(diff_values_path, "rb") as f:
        diffs: list[float] = pickle.load(f)
    for round in range(train_rounds):
        train(
            model_name=f"{model_name}_{round}",
            number_of_adv_validators=number_of_adv_validators,
            number_of_validators=number_of_validators,
            dataset_name=dataset_name,
            size_postfix=size_postfix,
            variant=BaseTask(),
            batch_size=batch_size,
            lr=lr,
            epochs=epochs,
            save_every=save_every,
            slot_capture=slot_capture,
        )
        for weight_up in weight_up_zero_class_options:
            train(
                model_name=f"{model_name}_zw={weight_up}_{round}",
                number_of_adv_validators=number_of_adv_validators,
                number_of_validators=number_of_validators,
                dataset_name=dataset_name,
                size_postfix=size_postfix,
                variant=DiffTask(
                    len(diffs)
                ),  # it might be smaller than the original di
                batch_size=batch_size,
                lr=lr,
                epochs=epochs,
                save_every=save_every,
                zero_class_mult=weight_up,
                slot_capture=slot_capture,
            )

    deprecated_commits = get_commit_and_parents(
        read_depracated(),
    )

    if slot_capture:
        assert warmup_rounds is not None
        result = infer_slot_capture(
            number_of_validators=number_of_validators,
            number_of_adv_validators=number_of_adv_validators,
            dataset=dataset_name,
            diff_clusters=len(diffs),
            size_postfix=size_postfix,
            num_rounds=infer_rounds,
            votes_sample=votes_sample,
            deprecated_commits=deprecated_commits,
            warmup_rounds=warmup_rounds,
        )

    result = infer(
        number_of_validators=number_of_validators,
        number_of_adv_validators=number_of_adv_validators,
        dataset=dataset_name,
        diff_clusters=len(diffs),
        size_postfix=size_postfix,
        num_rounds=infer_rounds,
        votes_sample=votes_sample,
        deprecated_commits=deprecated_commits,
    )

    diff_model_entry = best_model(
        number_of_adv_validators=number_of_adv_validators,
        number_of_validators=number_of_validators,
        variant=DiffTask(len(diffs)),
        dataset_name=dataset_name,
        depracated_commits=deprecated_commits,
    )
    base_entry = best_model(
        number_of_adv_validators=number_of_adv_validators,
        number_of_validators=number_of_validators,
        variant=BaseTask(),
        dataset_name=dataset_name,
        depracated_commits=deprecated_commits,
    )

    now = datetime.now()
    formatted = now.strftime("%Y-%m-%d_%H-%M")
    run_folder = os.path.join(RUN_FOLDER, f"{formatted}_{model_name}")
    os.makedirs(run_folder)
    result_file = os.path.join(run_folder, "result.json")
    with open(result_file, "w") as f:
        json.dump(
            {
                "inference_result": result,
                "number_of_validators": number_of_validators,
                "number_of_adv_validators": number_of_adv_validators,
                "size_postfix": size_postfix,
                "epoch_sample_size": epoch_sample_size,
                "votes_sample": votes_sample,
                "dist_compression_size": dist_compression_size,
                "diff_cluster_size": diff_cluster_size,
                "tree_batching": tree_batching,
                "iteration": iteration,
                "dataset_name": dataset_name,
                "train_weight": train_weight,
                "val_weight": val_weight,
                "model_name": model_name,
                "base_model_name": base_entry.name,
                "diff_model_name": diff_model_entry.name,
                "train_rounds": train_rounds,
                "batch_size": batch_size,
                "lr": lr,
                "weight_up_zero_class_options": weight_up_zero_class_options,
                "epochs": epochs,
                "save_every": save_every,
                "infer_rounds": infer_rounds,
                "slot_capture": slot_capture,
                "warmup_rounds": warmup_rounds,
            },
            f,
            indent=2,
        )
    print(f"Results saved to {result_file}")


def main():
    parser = argparse.ArgumentParser(description="Config file")
    parser.add_argument("file", help="Path to the config file")
    args = parser.parse_args()
    with open(args.file, "r") as f:
        data = yaml.safe_load(f)

    pipeline(**data)


if __name__ == "__main__":
    main()

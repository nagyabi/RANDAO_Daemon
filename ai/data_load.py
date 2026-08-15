import json
from numbers import Real
import os
from typing import Literal
import torch
from torch.utils.data import Dataset, DataLoader

from ai.base import BaseTask, DiffTask, Task, ValueTask
from utils import DATASET_FOLDER, path_format


class BaseDataset(Dataset):
    def __init__(self, json_path: str, classification: bool = False):
        """
        Args:
        json_path (str): path to JSON file with data.
        classification (bool): whether target is int class (True) or float (False).
        """
        with open(json_path, "r") as f:
            self.data = json.load(f)

        self.classification = classification

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx) -> tuple[torch.Tensor, torch.Tensor, Real]:
        bin_array, vote_array, target = self.data[idx]

        bin_tensor = torch.tensor(bin_array, dtype=torch.float32)
        vote_tensor = torch.tensor(vote_array, dtype=torch.float32)

        if self.classification:
            target_tensor = torch.tensor(int(target), dtype=torch.long)
        else:
            target_tensor = torch.tensor(float(target), dtype=torch.float32)

        return bin_tensor, vote_tensor, target_tensor


class ValuesDataset(Dataset):
    def __init__(self, json_path: str, after: list[int], diff: int):
        """
        Args:
        json_path (str): path to JSON file with data
        """
        with open(json_path, "r") as f:
            data = json.load(f)

        self.data = [
            entry[2:] for entry in data if entry[0] == after and entry[1] == diff
        ]

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx) -> tuple[torch.Tensor, torch.Tensor, Real]:
        bin_array, vote_array, target = self.data[idx]

        bin_tensor = torch.tensor(bin_array, dtype=torch.float32)
        vote_tensor = torch.tensor(vote_array, dtype=torch.float32)

        target_tensor = torch.tensor(float(target), dtype=torch.float32)

        return bin_tensor, vote_tensor, target_tensor


def get_base_dataloader(
    number_of_adv_validators: int,
    number_of_validators: int,
    task: Literal["train", "val", "test"],
    name: str,
    splitting: bool,
    realistic_votes: bool,
    batch_size: int = 32,
    shuffle: bool = True,
    classification: bool = False,
):
    json_path = os.path.join(
        DATASET_FOLDER,
        path_format(adv=number_of_adv_validators, all_vals=number_of_validators, splitting=splitting, realistic_votes=realistic_votes),
        name,
        task,
        "diff.json" if classification else "base.json",
    )
    dataset = BaseDataset(json_path, classification=classification)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def get_value_dataset_loader(
    number_of_adv_validators: int,
    number_of_validators: int,
    task: Literal["train", "val", "test"],
    name: str,
    splitting: bool,
    realistic_votes: bool,
    diff: int,
    after: str,
    batch_size: int = 32,
    shuffle: bool = True,
):
    json_path = os.path.join(
        DATASET_FOLDER,
        path_format(adv=number_of_adv_validators, all_vals=number_of_validators, splitting=splitting, realistic_votes=realistic_votes),
        name,
        task,
        "value.json",
    )
    dataset = ValuesDataset(
        json_path, after=[1 if ch == "A" else 0 for ch in after], diff=diff
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def get_dataloader(variant: Task, **kwargs):
    if isinstance(variant, BaseTask):
        return get_base_dataloader(classification=False, **kwargs)
    elif isinstance(variant, DiffTask):
        return get_base_dataloader(classification=True, **kwargs)
    elif isinstance(variant, ValueTask):
        return get_value_dataset_loader(
            diff=variant.diff,
            after=variant.after,
            **kwargs,
        )
    else:
        raise ValueError(f"Unrecognized task {variant}")


if __name__ == "__main__":
    dataloader = get_base_dataloader(
        number_of_adv_validators=int(1_000_000 * 0.4301),
        number_of_validators=1_000_000,
        task="train",
        name="first",
        batch_size=8,
        shuffle=True,
        classification=True,
    )
    for atsr, votes, exp in dataloader:
        print(f"{atsr=}")
        print(f"{votes=}")
        print(f"{exp=}")
        break

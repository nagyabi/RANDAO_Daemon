from dataclasses import dataclass
from typing import Any, Collection
from matplotlib import pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
import json
import os
from tqdm import tqdm
from ai.base import BaseTask, DiffTask, Task, ValueTask
from ai.data_load import get_dataloader
from ai.model import Med1DNet
from ai.train import eval_data
from utils import (
    MODEL_FOLDER,
    get_commit_and_parents,
    path_format,
    read_depracated,
)  # assumes model + dataset in model.py


@dataclass
class ValLossModel:
    name: str
    epoch: int
    train_loss: float
    val_loss: float
    val_hunter: float
    path: str


def best_model_with_name(
    model_name: str,
    number_of_adv_validators: int,
    number_of_validators: int,
    splitting: bool,
    realistic_votes: bool,
    variant: Task,
    dataset_name: str | None,
    depracated_commits: Collection[str],
) -> ValLossModel | None:
    save_dir = os.path.join(
        MODEL_FOLDER,
        model_name,
        path_format(adv=number_of_adv_validators, all_vals=number_of_validators, splitting=splitting, realistic_votes=realistic_votes),
        variant.folder(),
    )
    if not os.path.exists(save_dir):
        # print(f"Model named {model_name} does not exists")
        return None

    metadata_path = os.path.join(save_dir, "metadata.json")
    if not os.path.exists(metadata_path):
        # print(f"For model {model_name}, no metadata was found")
        return None
    with open(metadata_path, "r") as f:
        metadata = json.load(f)

    if dataset_name is not None:

        if metadata["dataset_name"] != dataset_name:
            # print(
            #     f"Model named {model_name} was found, but not trained on {dataset_name}, instead on {metadata['dataset_name']}"
            # )
            return None
    commit: str = metadata["commit"]
    if commit in depracated_commits:
        # print(f"Model {model_name} is depracated")
        return None

    # Load metrics.json
    metrics_path = os.path.join(save_dir, "metrics.json")
    with open(metrics_path, "r") as f:
        metrics: dict[str, dict[int, Any]] = json.load(f)

    # Find best epoch (lowest val_loss)
    val_losses: dict[int, float] = {
        int(epoch): value for epoch, value in metrics["val_loss"].items()
    }
    train_losses: dict[int, float] = {
        int(epoch): value for epoch, value in metrics["train_loss"].items()
    }

    model_files = os.listdir(save_dir)
    epoch_to_filename = {
        int(file.split("model_epoch")[1].split(".")[0]): os.path.join(save_dir, file)
        for file in model_files
        if file.endswith(".pt")
    }
    best_epoch, path = min(epoch_to_filename.items(), key=lambda x: val_losses[x[0]])
    return ValLossModel(
        name=model_name,
        epoch=best_epoch,
        train_loss=train_losses[best_epoch],
        val_loss=val_losses[best_epoch],
        val_hunter=metrics["val_hunter"][str(best_epoch)],
        path=path,
    )


def best_model(
    number_of_adv_validators: int,
    number_of_validators: int,
    splitting: bool,
    realistic_votes: bool,
    variant: Task,
    depracated_commits: Collection[str],
    dataset_name: str | None = None,
) -> ValLossModel | None:
    model_names = os.listdir(MODEL_FOLDER)
    entries: list[ValLossModel | None] = []
    for model_name in model_names:
        entries.append(
            best_model_with_name(
                model_name,
                number_of_adv_validators=number_of_adv_validators,
                number_of_validators=number_of_validators,
                splitting=splitting,
                realistic_votes=realistic_votes,
                variant=variant,
                dataset_name=dataset_name,
                depracated_commits=depracated_commits,
            )
        )

    filtered = [entry for entry in entries if entry is not None]
    if not filtered:
        return None
    return max(filtered, key=lambda x: x.val_hunter)


def load_model(
    path: str,
    input_size: int,
    device: torch.device,
    variant: Task,
) -> Med1DNet:
    m = None
    if isinstance(variant, DiffTask):
        m = variant.num_of_categories
    model = Med1DNet(input_size, m).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    return model


def evaluate(
    model_entry: ValLossModel,
    number_of_adv_validators: int,
    number_of_validators: int,
    splitting: bool,
    realistic_votes: bool,
    dataset_name: str,
    input_size: int,
    variant: Task,
    batch_size=32,
    task: str = "test",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Best epoch: {model_entry.epoch}, ValLoss={model_entry.val_loss:.4f} Hunter={model_entry.val_hunter:.4f}"
    )

    # Load model
    m = None
    if isinstance(variant, DiffTask):
        m = variant.num_of_categories
    model = load_model(model_entry.path, input_size, device, variant)
    model.eval()

    # Dataset & loader
    loader = get_dataloader(
        variant,
        number_of_adv_validators=number_of_adv_validators,
        number_of_validators=number_of_validators,
        splitting=splitting,
        realistic_votes=realistic_votes,
        task=task,
        name=dataset_name,
        batch_size=batch_size,
        shuffle=False,
    )

    # Eval loop
    preds: list[float] = []
    gts: list[float] = []

    total_loss = 0.0
    criterion = (
        torch.nn.CrossEntropyLoss()
        if variant.classification()
        else torch.nn.MSELoss(reduction="sum")
    )

    with torch.no_grad():
        for bin_array, vote_array, target in tqdm(loader, desc="Evaluating"):
            bin_array, vote_array, target = (
                bin_array.to(device),
                vote_array.to(device),
                target.to(device),
            )
            outputs = model(bin_array, vote_array)

            loss = criterion(outputs, target)
            total_loss += loss.item()

            if variant.classification():
                gts.extend(int(v) for v in target)
                preds.extend(int(torch.argmax(v)) for v in outputs)
            else:
                preds.extend([float(t) for t in outputs])
                gts.extend([float(t) for t in target])

    avg_loss = total_loss / len(loader.dataset)
    evaled = eval_data(gts, preds, variant)

    if variant.classification():
        print(f"Eval CrossEntropy Loss: {avg_loss:.4f}")
        for row in evaled["confusion_matrix"]:
            print(" ".join([str(r) for r in row]))
    else:
        print(f"Eval MSE: {avg_loss:.4f}")
        plot_predictions(gts, preds)


def plot_predictions(
    gt: list[float], pred: list[float], title="Predictions vs Ground Truth"
):
    """
    gt: array-like of ground truth values
    pred: array-like of predicted values
    """
    plt.figure(figsize=(6, 6))
    plt.scatter(gt, pred, alpha=0.6, color="blue", label="Predictions")
    plt.plot(
        [min(gt), max(gt)], [min(gt), max(gt)], color="red", linestyle="--", label="y=x"
    )
    plt.xlabel("Ground Truth")
    plt.ylabel("Predictions")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    dataset_name = "empty"
    number_of_adv_validators = 400000 # 100050 # 300050# -1 # int(1_000_000 * 0.25)
    number_of_validators = 1_000_000
    variant = DiffTask(2)  # ValueTask(2, "H")
    deprecated_commits = get_commit_and_parents(
        read_depracated(),
    )
    model_entry = best_model(
        
        number_of_adv_validators=number_of_adv_validators,
        number_of_validators=number_of_validators,
        variant=variant,
        dataset_name=dataset_name,
        depracated_commits=deprecated_commits,
        splitting=True,
        realistic_votes=True
    )
    print(f"{model_entry=}")
    print()
    assert model_entry is not None
    evaluate(
        model_entry=model_entry,
        number_of_adv_validators=number_of_adv_validators,
        number_of_validators=number_of_validators,
        splitting=True,
        realistic_votes=True,
        dataset_name=dataset_name,
        input_size=20,
        variant=variant,
        batch_size=32,
        task="val",
    )

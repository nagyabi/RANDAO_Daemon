from collections import defaultdict
from datetime import datetime
from numbers import Real
from typing import Any, Sequence
from matplotlib import pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import json
import os
from ai.base import BaseTask, DiffTask, Task
from ai.model import Med1DNet
from ai.data_load import get_dataloader
from utils import DATASET_FOLDER, MODEL_FOLDER, get_current_commit, path_format


def eval_data(
    gts: Sequence[Real], preds: Sequence[Real], variant: Task
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    if isinstance(variant, DiffTask):
        confusion_matrix = np.zeros(
            shape=(variant.num_of_categories, variant.num_of_categories), dtype=np.int32
        )
        for gt, pred in zip(gts, preds):
            confusion_matrix[int(gt), int(pred)] += 1
        result["confusion_matrix"] = confusion_matrix.tolist()
        hunter = 0.0
        for cl in range(variant.num_of_categories):
            hunter += confusion_matrix[cl, cl] / (
                np.sum(confusion_matrix[cl, :]) + 1e-6
            )
        result["val_hunter"] = hunter / variant.num_of_categories
    else:
        data: list[tuple[float, float]] = []
        for gt, pred in zip(gts, preds):
            data.append((float(gt), float(pred)))
        result["points"] = data
    return result


def train(
    model_name: str,
    number_of_adv_validators: int,
    number_of_validators: int,
    dataset_name: str,
    size_postfix: int,
    variant: Task,
    slot_capture: bool,
    splitting: bool,
    realistic_votes: bool,
    batch_size=32,
    lr=1e-3,
    epochs=20,
    save_every=5,
    zero_class_mult: float | None = None,
):
    similar_dataset_folder = os.path.join(
        DATASET_FOLDER,
        path_format(adv=number_of_adv_validators, all_vals=number_of_validators, splitting=splitting, realistic_votes=realistic_votes),
    )

    indexing_path = os.path.join(similar_dataset_folder, "index.json")
    with open(indexing_path, "r") as f:
        index_data: list[dict[str, Any]] = json.load(f)
    matching = [entry for entry in index_data
                if entry["name"] == dataset_name and entry.get("splitting", True) == splitting and entry.get("realistic_votes", True) == realistic_votes][0]
    assert (
        matching.get("slot_capture", False) == slot_capture
    ), f"Slot capture type ({slot_capture}) should match for dataset {dataset_name}."

    save_dir = os.path.join(
        MODEL_FOLDER,
        model_name,
        path_format(adv=number_of_adv_validators, all_vals=number_of_validators, splitting=splitting, realistic_votes=realistic_votes),
        variant.folder(),
    )
    if os.path.exists(save_dir):
        print(f"Model named {model_name} already exists")
        return
    os.makedirs(save_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Dataset & DataLoaders
    m = None
    if isinstance(variant, DiffTask):
        m = variant.num_of_categories
    classification = m is not None

    train_loader = get_dataloader(
        variant,
        number_of_adv_validators=number_of_adv_validators,
        number_of_validators=number_of_validators,
        splitting=splitting,
        realistic_votes=realistic_votes,
        task="train",
        name=dataset_name,
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = get_dataloader(
        variant,
        number_of_adv_validators=number_of_adv_validators,
        number_of_validators=number_of_validators,
        splitting=splitting,
        realistic_votes=realistic_votes,
        task="val",
        name=dataset_name,
        batch_size=batch_size,
        shuffle=True,
    )
    # Model
    model = Med1DNet(input_size=size_postfix, m=m).to(device)

    # Loss
    if classification:
        assert zero_class_mult is not None
        expected: list[int] = []
        for _, _, target in train_loader:
            expected.extend([int(t) for t in target])
        weights: dict[int, int] = defaultdict(int)
        for target in expected:
            weights[target] += 1
        weight_tensor = torch.tensor(
            [1 / weights[i] for i in sorted(weights)], dtype=torch.float32
        ).to(device)
        weight_tensor[0] * zero_class_mult
        criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    else:
        criterion = nn.MSELoss()

    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=lr)

    # Metrics storage
    history = {"train_loss": {}, "val_loss": {}}

    os.makedirs(save_dir, exist_ok=True)

    for epoch in tqdm(range(1, epochs + 1), desc=f"Training model {model_name}"):
        model.train()
        running_loss = 0.0

        for bin_array, vote_array, target in train_loader:
            bin_array, vote_array, target = (
                bin_array.to(device),
                vote_array.to(device),
                target.to(device),
            )

            optimizer.zero_grad()
            outputs = model(bin_array, vote_array)

            loss = criterion(outputs, target)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * bin_array.size(0)

        epoch_train_loss = running_loss / len(train_loader.dataset)
        history["train_loss"][epoch] = epoch_train_loss

        # Validation
        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            gts: list[Real] = []
            preds: list[Real] = []
            for bin_array, vote_array, target in val_loader:
                bin_array, vote_array, target = (
                    bin_array.to(device),
                    vote_array.to(device),
                    target.to(device),
                )
                outputs = model(bin_array, vote_array)

                loss = criterion(outputs, target)
                val_loss += loss.item() * bin_array.size(0)
                if variant.classification():
                    gts.extend(int(v) for v in target)
                    preds.extend(int(torch.argmax(v)) for v in outputs)
                else:
                    gts.extend(float(v) for v in target)
                    preds.extend(float(v) for v in outputs)

        epoch_val_loss = val_loss / len(val_loader.dataset)
        history["val_loss"][epoch] = epoch_val_loss
        evaled = eval_data(gts, preds, variant)
        if "val_hunter" not in evaled:
            evaled["val_hunter"] = -epoch_val_loss

        for kpi, value in evaled.items():
            if kpi not in history:
                history[kpi] = {}
            history[kpi][epoch] = value

        # print(
        #    f"Epoch {epoch}: TrainLoss={epoch_train_loss:.4f}, ValLoss={epoch_val_loss:.4f}"
        # )

        # Save model
        if epoch % save_every == 0:
            model_path = os.path.join(save_dir, f"model_epoch{epoch}.pt")
            torch.save(model.state_dict(), model_path)

    # Save metrics to JSON
    metrics_path = os.path.join(save_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(history, f, indent=2)

    plot_path = os.path.join(save_dir, "train.png")
    plt.figure(figsize=(8, 6))

    epochs = list(history["train_loss"].keys())
    plt.plot(
        epochs, list(history["train_loss"].values()), label="Train Loss", marker="o"
    )

    epochs = list(history["val_loss"].keys())
    plt.plot(
        epochs, list(history["val_loss"].values()), label="Validation Loss", marker="o"
    )

    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()

    # print(f"Loss plot saved to {save_path}")

    metadata_path = os.path.join(save_dir, "metadata.json")
    now = datetime.now()
    formatted = now.strftime("%Y.%m.%d %H:%M")

    metadata = {
        "adv": number_of_adv_validators,
        "all": number_of_validators,
        "splitting": splitting,
        "realistic_votes": realistic_votes,
        "size": size_postfix,
        "dataset_name": dataset_name,
        "name": model_name,
        "commit": get_current_commit(),
        "time": formatted,
    }
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print("Training complete. Metrics saved at:", metrics_path)

def train_all():
    train(
        model_name="all_knowing",
        number_of_adv_validators=-1,
        number_of_validators=1_000_000,
        dataset_name="empty",
        size_postfix=20,
        variant=DiffTask(2),
        batch_size=32,
        lr=1e-4,
        epochs=500,
        save_every=5,
        slot_capture=False,
        zero_class_mult=1.5,
        splitting=False,
        realistic_votes=False,
    )

if __name__ == "__main__":
    train_all()

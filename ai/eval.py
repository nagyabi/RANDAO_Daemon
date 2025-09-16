from dataclasses import dataclass
from matplotlib import pyplot as plt
import torch
from torch.utils.data import DataLoader
import json
import os
from tqdm import tqdm
from ai.base import BaseTask, DiffTask, Task, ValueTask
from ai.data_load import get_dataloader
from ai.model import Med1DNet
from utils import MODEL_FOLDER  # assumes model + dataset in model.py


@dataclass
class ValLossModel:
    name: str
    epoch: int
    train_loss: float
    val_loss: float
    path: str


def best_model_with_name(
    model_name: str,
    number_of_adv_validators: int,
    number_of_validators: int,
    variant: Task,
    dataset_name: str,
) -> ValLossModel | None:
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    save_dir = os.path.join(
        MODEL_FOLDER,
        model_name,
        f"adv={number_of_adv_validators},all={number_of_validators}",
        variant.folder(),
    )
    if not os.path.exists(save_dir):
        print(f"Model named {model_name} does not exists")
        return None

    if dataset_name is not None:
        metadata_path = os.path.join(save_dir, "metadata.json")
        if not os.path.exists(metadata_path):
            print(f"For model {model_name}, no metadata was found")
            return None
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
        if metadata["dataset_name"] != dataset_name:
            print(f"Model named {model_name} was found, but not trained on {dataset_name}, instead on {metadata['dataset_name']}")
            return None
    
    # Load metrics.json
    metrics_path = os.path.join(save_dir, "metrics.json")
    with open(metrics_path, "r") as f:
        metrics = json.load(f)

    # Find best epoch (lowest val_loss)
    val_losses: list[float] = metrics["val_loss"]
    epoch_to_val_loss = {i: loss for i, loss in enumerate(val_losses, start=1)}
    train_losses: list[float] = metrics["train_loss"]
    epoch_to_train_loss = {i: loss for i, loss in enumerate(train_losses, start=1)}
    model_files = os.listdir(save_dir)
    epoch_to_filename = {
        int(file.split("model_epoch")[1].split(".")[0]): os.path.join(save_dir, file)
        for file in model_files
        if file.endswith(".pt")
    }
    best_epoch, path = min(
        epoch_to_filename.items(), key=lambda x: epoch_to_val_loss[x[0]]
    )
    return ValLossModel(
        name=model_name,
        epoch=best_epoch,
        train_loss=epoch_to_train_loss[best_epoch],
        val_loss=epoch_to_val_loss[best_epoch],
        path=path,
    )


def best_model(
    number_of_adv_validators: int,
    number_of_validators: int,
    variant: Task,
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
                variant=variant,
                dataset_name=dataset_name
            )
        )

    filtered = [entry for entry in entries if entry is not None]
    if not filtered:
        return None
    return min(filtered, key=lambda x: x.val_loss)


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
    dataset_name: str,
    input_size: int,
    variant: Task,
    batch_size=32,
    task: str = "test",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Best epoch: {model_entry.epoch}, ValLoss={model_entry.val_loss:.4f}")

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
        task=task,
        name=dataset_name,
        batch_size=batch_size,
        shuffle=False,
    )

    # Eval loop
    confusion_matrix = None
    preds: list[float] = []
    gts: list[float] = []
    if variant.classification():
        confusion_matrix = [[0] * variant.num_of_categories for _ in range(variant.num_of_categories)]
    
    
    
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
            
            
            
            if confusion_matrix is not None:
                for out, exp in zip(outputs, target):
                    
                    confusion_matrix[int(exp)][int(torch.argmax(out))] += 1
            else:
                preds.extend([float(t) for t in outputs])
                gts.extend([float(t) for t in target])
                for gt, pred, bin, vote in zip(target, outputs, bin_array, vote_array):
                    if abs(gt - pred) > 1.2:
                        print(f"{gt=}")
                        print(f"{pred=}")
                        print("".join(["A" if b == 1 else "H" for b in bin]))
                        

    avg_loss = total_loss / len(loader.dataset)

    if variant.classification:
        print(f"Eval CrossEntropy Loss: {avg_loss:.4f}")
    else:
        print(f"Eval MSE: {avg_loss:.4f}")
    
    if confusion_matrix is not None:
        print(confusion_matrix)
    else:
        plot_predictions(gts, preds)

def plot_predictions(gt: list[float], pred: list[float], title="Predictions vs Ground Truth"):
    """
    gt: array-like of ground truth values
    pred: array-like of predicted values
    """
    plt.figure(figsize=(6,6))
    plt.scatter(gt, pred, alpha=0.6, color='blue', label='Predictions')
    plt.plot([min(gt), max(gt)], [min(gt), max(gt)], color='red', linestyle='--', label='y=x')
    plt.xlabel("Ground Truth")
    plt.ylabel("Predictions")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    number_of_adv_validators = int(1_000_000 * 0.4301)
    number_of_validators = 1_000_000
    variant = BaseTask() # DiffTask(2)  # ValueTask(0, "A")
    model_entry = best_model(
        number_of_adv_validators=number_of_adv_validators,
        number_of_validators=number_of_validators,
        variant=variant,
        dataset_name="second",
    )
    print(f"{model_entry=}")
    print()
    assert model_entry is not None
    evaluate(
        model_entry=model_entry,
        number_of_adv_validators=number_of_adv_validators,
        number_of_validators=number_of_validators,
        dataset_name="second",
        input_size=15,
        variant=variant,
        batch_size=32,
        task="test",
    )

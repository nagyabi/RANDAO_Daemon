import csv
import os
from typing import Any

import yaml

from utils import RUN_FOLDER, SLOTS_PER_EPOCH

FIX_COLUMNS = ["date", "model_name", "alpha", "effective_balance", "inference_result", "slot_capture", "splitting", "realistic_votes", "rounds", "size_postfix", "number_of_adv_validators", "number_of_validators"]

def _build_columns(data: list[dict[str, Any]]) -> list[str]:
    """Collect column names in order of first appearance across all rows."""
    columns: list[str] = []
    seen: set[str] = set()
    for row in data:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                columns.append(key)
    
    
    return FIX_COLUMNS + [c for c in columns if c not in FIX_COLUMNS]


def visualize_as_csv(data: list[dict[str, Any]], to_file: str) -> None:
    def transform_col(col: str) -> str:
        replaced = col.replace("_", " ")
        return replaced[0].upper() + replaced[1:]
    
    columns = _build_columns(data)

    with open(to_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow([transform_col(col) for col in columns])
        for row in data:
            writer.writerow(row.get(col, "-") for col in columns)

def collect_reports() -> list[dict[str, Any]]:
    files = [os.path.join(RUN_FOLDER, file, "result.json") for file in os.listdir(RUN_FOLDER)]
    data: list[dict[str, Any]] = []
    for file in sorted(files):
        date, hms = file.split("/")[1].split("_")[:2]
        entry: dict[str, Any] = {"date": date.replace("-", ".") + " " + hms.replace("-", ":")}
        with open(file, "r") as f:
            entry.update(yaml.safe_load(f))
        
        entry["alpha"] = round(entry.get("alpha", entry["number_of_adv_validators"] / entry["number_of_validators"]) * 100, 3)
        entry["effective_balance"] = round(entry.get("effective_balance", entry["inference_result"] * 100 / SLOTS_PER_EPOCH), 3)
        entry["inference_result"] = round(entry["inference_result"], 3)
        entry["slot_capture"] = entry.get("slot_capture", False)
        entry["splitting"] = entry.get("splitting", True)
        entry["realistic_votes"] = entry.get("realistic_votes", True)
        entry["rounds"] = entry.get("rounds", entry["infer_rounds"])
        
        data.append(entry)
    
    return data

if __name__ == "__main__":
    data = collect_reports()

    visualize_as_csv(data, "results.csv")
    print("Wrote results.csv")
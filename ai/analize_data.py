import matplotlib.pyplot as plt
from tqdm import tqdm

from ai.data_load import get_base_dataloader, get_value_dataset_loader

values: list[float] = []

dataloader = get_base_dataloader(
    number_of_adv_validators=int(1_000_000 * 0.4301),
    number_of_validators=1_000_000,
    task="train",
    name="second",
    # diff=1,
    # after="H",
    batch_size=32,
    classification=True,
)

for _, _, val in tqdm(dataloader):
    values.extend([float(v) for v in val])

mean = sum(values) / len(values)
print(sum((v - mean) ** 2 for v in values) / len(values))

plt.hist(values, bins=100)
plt.show()

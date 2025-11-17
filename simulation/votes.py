import os
import pickle
import random

import numpy as np
from tqdm import tqdm

from utils import CACHE_FOLDER, SLOTS_PER_EPOCH


def votes(num_of_all: int, num_of_adv: int) -> list[float]:
    """
    Returns numpy array lenght of SLOTS_PER_EPOCH with alphas
    """
    array = np.zeros(num_of_all)
    array[:num_of_adv] = 1
    array = np.random.permutation(array)
    limits = [(i * num_of_all) // SLOTS_PER_EPOCH for i in range(SLOTS_PER_EPOCH)] + [num_of_all]
    return [
        float(np.sum(array[i:j]) / (j - i)) for i, j in zip(limits[:-1], limits[1:])
    ]


class VoteSimulator:
    def __init__(self, num_of_all: int, num_of_adv: int):
        self.num_of_all = num_of_all
        self.num_of_adv = num_of_adv
        folder = os.path.join(CACHE_FOLDER, "votes")
        self.cache_file = os.path.join(folder, f"N={num_of_all}#A={num_of_adv}.pkl")
        os.makedirs(os.path.split(self.cache_file)[0], exist_ok=True)
        self.data: list[list[float]] = []
        if os.path.exists(self.cache_file):
            with open(self.cache_file, "rb") as f:
                self.data = pickle.load(f)

    def grind(self, up_to: int) -> None:
        orig = len(self.data)
        if orig >= up_to:
            return None

        for _ in tqdm(range(up_to - orig), desc="Votes"):
            self.data.append(votes(self.num_of_all, self.num_of_adv))
        with open(self.cache_file, "wb") as f:
            pickle.dump(self.data, f)

    def __call__(self) -> list[float]:
        arr = random.choice(self.data)
        random.shuffle(arr)
        return arr


if __name__ == "__main__":
    N = 1_000_000
    alpha = 0.2
    simulator = VoteSimulator(N, int(N * alpha))
    simulator.grind(1_000)
    for _ in range(100000):
        (simulator())

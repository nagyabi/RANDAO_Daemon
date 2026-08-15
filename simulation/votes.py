from abc import ABC, abstractmethod
from dataclasses import dataclass
import os
import pickle
import random
import torch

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

class IVotes(ABC):
    def grind(self, up_to: int) -> None:
        pass

    @abstractmethod
    def __call__(self) -> list[float]: ...
    
    @abstractmethod
    def parallel_torch(self, N: int, device) -> torch.Tensor: ...

class VoteSimulator(IVotes):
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
    
    def parallel(self, N: int):
        n, m = self.data_arr.shape
        row_indices = np.random.randint(0, n, size=N)
        sampled_data = self.data_arr[row_indices]
        random_offsets = np.random.rand(N, m)
        permutation_indices = np.argsort(random_offsets, axis=1)
        row_grid = np.arange(N)[:, None]
        result = sampled_data[row_grid, permutation_indices]
        return result
    
    def parallel_torch(self, N: int, device):
        input_data = torch.tensor(self.data, dtype=torch.float32, device=device)
        

        n, m = input_data.shape
        row_indices = torch.randint(0, n, (N,), device=device)
        sampled_data = input_data[row_indices]
        random_offsets = torch.rand(N, m, device=device)
        permutation_indices = torch.argsort(random_offsets, dim=1)
        result = torch.gather(sampled_data, 1, permutation_indices)
        
        return result

@dataclass
class SingularVotes(IVotes):
    alpha: float
    
    def __call__(self):
        return [self.alpha] * SLOTS_PER_EPOCH
    
    def parallel_torch(self, N, device):
        return torch.full(size=(N, SLOTS_PER_EPOCH), fill_value=self.alpha, device=device)

if __name__ == "__main__":
    N = 1_000_000
    alpha = 0.5
    simulator = VoteSimulator(N, int(N * alpha))
    simulator.grind(1_000)
    #for _ in range(100000):
    print(torch.sum(simulator.parallel_torch(10, "cuda"), dim=1))

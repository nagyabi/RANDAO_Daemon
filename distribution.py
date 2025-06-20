from dataclasses import dataclass
import time
from typing import Sequence
import numpy as np

from utils import EPSILON


@dataclass(frozen=True)
class ApproximatedDistribution:
    distribution: np.ndarray

    def expected_value(self) -> np.float64:
        return np.average(self.distribution)

    def expected_value_in_distribution(self) -> "ApproximatedDistribution":
        exp_val = self.expected_value()
        return ApproximatedDistribution(
            np.array([exp_val for _ in self.distribution], dtype=np.float64)
        )

    def increase_sacrifice(self, sacrifice: int) -> "ApproximatedDistribution":
        return ApproximatedDistribution(distribution=self.distribution - sacrifice)

    def max(self, other: "ApproximatedDistribution") -> "ApproximatedDistribution":
        array1 = np.repeat(
            self.distribution[:, np.newaxis], len(other.distribution), axis=1
        )
        array2 = np.repeat(
            other.distribution[np.newaxis, :], len(self.distribution), axis=0
        )
        max_array = np.maximum(array1, array2)
        sorted_array = np.sort(max_array.flatten())
        array = sorted_array.reshape((len(other.distribution), len(self.distribution)))
        return ApproximatedDistribution(np.average(array, axis=1))

    def max_unknown(
        self, unknown: "ApproximatedDistribution"
    ) -> "ApproximatedDistribution":
        array1 = np.repeat(
            self.distribution[:, np.newaxis], len(unknown.distribution), axis=1
        )
        array2 = np.repeat(
            unknown.distribution[np.newaxis, :], len(self.distribution), axis=0
        )
        max_array = np.maximum(array1, array2)
        array = np.average(max_array, axis=1)
        return ApproximatedDistribution(distribution=array)


def compress_distribution(distribution: Sequence[float], out_size: int) -> np.ndarray:
    """
    Compresses a uniform distribution to a smaller distribution
    E.g. distribution=[0, 1, 3, 6], out_size=2 -> np.array([0.5, 4.5], dtype=np.float64)
    """
    assert out_size <= len(distribution)
    if out_size == len(distribution):
        return np.array(distribution, dtype=np.float64)
    result: list[float] = []
    prob_inp = 1 / len(distribution)
    prob_out = 1 / out_size
    acc_prob_in = 0.0

    cluster: list[float] = []
    for elem in distribution:
        prob = prob_inp
        while acc_prob_in + prob >= prob_out:
            assert acc_prob_in <= prob_out
            rest = acc_prob_in + prob - prob_out
            cluster.append(elem * (prob - rest))
            result.append(sum(cluster) * out_size)
            cluster = []
            acc_prob_in = 0.0
            prob = rest
        acc_prob_in += prob
        cluster.append(prob * elem)

    if len(result) < out_size:
        assert len(cluster) > 0
        result.append(sum(cluster) * out_size)
    assert len(result) == out_size

    return np.array(result, dtype=np.float64)


if __name__ == "__main__":
    pass

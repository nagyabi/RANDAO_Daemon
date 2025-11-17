from collections import defaultdict
from dataclasses import dataclass
from scipy.stats import binom
from typing import Protocol, Sequence, TypeVar
import numpy as np

from utils import EPSILON, SLOTS_PER_EPOCH


class DistributionLike(Protocol):
    def expected_value(self: "T_Distribution") -> np.float64: ...

    def expected_value_in_distribution(self: "T_Distribution") -> "T_Distribution": ...

    def increase_sacrifice(
        self: "T_Distribution", sacrifice: int
    ) -> "T_Distribution": ...

    def max(self: "T_Distribution", other: "T_Distribution") -> "T_Distribution": ...

    def max_unknown(
        self: "T_Distribution", unknown: "T_Distribution"
    ) -> "T_Distribution": ...

    def max_same(
        self: "T_Distribution", other: "T_Distribution"
    ) -> "T_Distribution": ...

    def max_const(self: "T_Distribution", const: float) -> "T_Distribution":
        pass


T_Distribution = TypeVar("T_Distribution", bound=DistributionLike)


def max_dists(dists: list[T_Distribution]) -> T_Distribution:
    while len(dists) > 1:
        new_dists: list[T_Distribution] = [
            a.max(b) for a, b in zip(dists[::2], dists[1::2])
        ]
        if len(dists) % 2 == 1:
            new_dists.append(dists[-1])
        dists = new_dists

    return dists[0]


@dataclass(frozen=True)
class ApproximatedDistribution:
    distribution: np.ndarray

    def expected_value(self) -> float:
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

    def max_same(self, other: "ApproximatedDistribution") -> "ApproximatedDistribution":
        return ApproximatedDistribution(
            np.maximum(self.distribution, other.distribution)
        )

    def max_const(self, const: float) -> "ApproximatedDistribution":
        return ApproximatedDistribution(np.maximum(self.distribution, const))


def compress_distribution(
    distribution: Sequence[float],
    out_size: int,
    inp_probs: Sequence[float] | None = None,
) -> np.ndarray:
    """
    Compresses a uniform distribution to a smaller distribution
    E.g. distribution=[0, 1, 3, 6], out_size=2 -> np.array([0.5, 4.5], dtype=np.float64)
    """
    # assert out_size <= len(distribution), f"{out_size=} {distribution=}"
    if out_size == len(distribution):
        return np.array(distribution, dtype=np.float64)
    result: list[float] = []
    prob_inp = 1 / len(distribution)
    prob_out = 1 / out_size
    acc_prob_in = 0.0

    cluster: list[float] = []
    for i, elem in enumerate(distribution):
        prob = prob_inp if inp_probs is None else inp_probs[i]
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


def binom_compressed(
    alpha: float, size: int, diff: float = 0.0
) -> ApproximatedDistribution:
    binomial = binom.pmf(np.arange(SLOTS_PER_EPOCH), SLOTS_PER_EPOCH - 1, alpha)

    val_to_prob: dict[float, float] = defaultdict(float)
    for i, prob in enumerate(binomial):
        for n_prob, val in [(1 - alpha, 0.0), (alpha, 1.0 + diff)]:
            val_to_prob[i + val] += prob * n_prob
    vals = sorted(list(val_to_prob))
    probs = [val_to_prob[v] for v in vals]
    dist = compress_distribution(vals, size, inp_probs=probs)
    return ApproximatedDistribution(distribution=dist)


def slot_capture_dist(alpha: float, size: int) -> ApproximatedDistribution:
    budget = alpha * size
    i = size - 1
    result: list[float] = [0.0] * size
    while budget > 0:
        if budget > 1:
            budget -= 1
            result[i] = 1.0
        else:
            result[i] = budget
            budget = 0
        i -= 1
    return ApproximatedDistribution(distribution=np.array(result, dtype=np.float32))


if __name__ == "__main__":
    print(slot_capture_dist(0.25, 8))

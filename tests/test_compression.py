from typing import Sequence
import numpy as np
import pytest

from mdp.distribution import compress_distribution

args = [
    ([0, 1, 4, 5], np.array([0.5, 4.5], dtype=np.float64)),
    ([0, 1, 4, 5], np.array([2.5], dtype=np.float64)),
    ([0, 2, 3, 5], np.array([1, 4], dtype=np.float64)),
    ([0, 1, 4, 5], np.array([2.5], dtype=np.float64)),
    ([1, 3], np.array([2], dtype=np.float64)),
    ([1, 3], np.array([1, 3], dtype=np.float64)),
    ([0, 1, 3, 7], np.array([0.25, 2, 6], dtype=np.float64)),
]


@pytest.mark.parametrize("input, expected_output", args)
def test_compression(input: Sequence[float], expected_output: np.ndarray):
    compressed = compress_distribution(input, out_size=len(expected_output))
    assert np.all(np.isclose(compressed, expected_output))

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


args_not_none = [
    ([0, 1, 4, 6], [0.1, 0.35, 0.15, 0.4], 1),
    ([0, 1, 4, 6], [0.1, 0.35, 0.15, 0.4], 2),
    ([0, 1, 4, 6], [0.1, 0.35, 0.15, 0.4], 3),
    ([1, 2, 3, 4, 5], [0.1, 0.2, 0.3, 0.3, 0.1], 1),
    ([1, 2, 3, 4, 5], [0.1, 0.2, 0.3, 0.3, 0.1], 2),
    ([1, 2, 3, 4, 5], [0.1, 0.2, 0.3, 0.3, 0.1], 3),
    ([1, 2, 3, 4, 5], [0.1, 0.2, 0.3, 0.3, 0.1], 4),
    ([1, 2, 5], [0.6, 0.05, 0.35], 1),
    ([1, 2, 5], [0.6, 0.05, 0.35], 2),
]


@pytest.mark.parametrize("inp, probs, out_size", args_not_none)
def test_compression_with_probs(inp: list[float], probs: list[float], out_size: int):
    N = 100_000
    generator = np.random.default_rng(42)
    output = compress_distribution(inp, out_size, probs)
    choices = generator.choice(inp, size=N * out_size, p=probs)
    array = np.sort(choices)
    simulated = np.array(
        [np.average(array[i * N : (i + 1) * N]) for i in range(out_size)],
        dtype=np.float64,
    )
    assert np.all(np.abs(simulated - output) < 0.01)

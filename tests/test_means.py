import numpy as np
import pytest

from mdp.utils import means


arguments = [
    (np.array([1, 2, 2, 4, 5, 9])),
    (np.array([3, 4, 7, 11, 34, 50])),
    (np.array([0, 1.2, 2.5, 2.9, 8, 8.1])),
    (np.array([6, 10, 21, 28, 29.6])),
]


@pytest.mark.parametrize("array", arguments)
def test_means(array: np.ndarray):
    result = means(array)
    assert result.shape == (len(array) + 1,) * 2
    for i in range(result.shape[0]):
        for j in range(result.shape[1]):
            if i < j:
                expected = np.sum((array[i:j] - np.average(array[i:j])) ** 2)
                assert abs(result[i, j] - expected) < 10e-8

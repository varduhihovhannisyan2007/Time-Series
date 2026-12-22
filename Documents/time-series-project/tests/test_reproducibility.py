import random

import numpy as np

from ts_forecasting.utils.reproducibility import set_global_seed


def test_python_random_is_reproducible():
    set_global_seed(42)
    first_result = random.random()

    set_global_seed(42)
    second_result = random.random()

    assert first_result == second_result


def test_numpy_random_is_reproducible():
    set_global_seed(42)
    first_result = np.random.random()

    set_global_seed(42)
    second_result = np.random.random()

    assert first_result == second_result


def test_default_seed_is_42():
    set_global_seed()
    default_python_result = random.random()
    default_numpy_result = np.random.random()

    set_global_seed(42)
    expected_python_result = random.random()
    expected_numpy_result = np.random.random()

    assert default_python_result == expected_python_result
    assert default_numpy_result == expected_numpy_result


def test_different_seeds_produce_different_results():
    set_global_seed(42)
    first_result = random.random()

    set_global_seed(123)
    second_result = random.random()

    assert first_result != second_result

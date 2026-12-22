import random

import numpy as np


def set_global_seed(seed: int = 42) -> None:
    """
    Set random seeds for reproducible experiments.

    Args:
        seed: Integer value used to initialize random generators.
    """
    random.seed(seed)
    np.random.seed(seed)

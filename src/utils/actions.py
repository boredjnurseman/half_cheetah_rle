"""Action conversion at the policy/environment boundary."""

import numpy as np
from numpy.typing import ArrayLike


def scale_action(normalised_action: ArrayLike, low: ArrayLike, high: ArrayLike) -> np.ndarray:
    normalized = np.asarray(normalised_action, dtype=np.float32)
    lower = np.asarray(low, dtype=np.float32)
    upper = np.asarray(high, dtype=np.float32)
    if normalized.shape != lower.shape or lower.shape != upper.shape:
        raise ValueError("action and bound shapes must match")
    if np.any(lower >= upper):
        raise ValueError("every action lower bound must be below its upper bound")
    return lower + 0.5 * (normalized + 1.0) * (upper - lower)


def sample_normalised_action(action_dim: int, rng: np.random.Generator) -> np.ndarray:
    if action_dim <= 0:
        raise ValueError("action_dim must be positive")
    return rng.uniform(-1.0, 1.0, size=action_dim).astype(np.float32)

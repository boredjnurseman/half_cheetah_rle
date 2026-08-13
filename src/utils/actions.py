"""Convert actions at the normalised policy/environment boundary."""

import numpy as np
from numpy.typing import ArrayLike


def scale_action(
    normalised_action: ArrayLike,
    low: ArrayLike,
    high: ArrayLike,
) -> np.ndarray:
    """Map a normalised action from ``[-1, 1]`` into environment bounds."""
    action = np.asarray(normalised_action, dtype=np.float32)
    lower = np.asarray(low, dtype=np.float32)
    upper = np.asarray(high, dtype=np.float32)

    if action.shape != lower.shape or lower.shape != upper.shape:
        raise ValueError("action and bound shapes must match")
    if np.any(lower >= upper):
        raise ValueError("every action lower bound must be below its upper bound")

    # Replay and the actor stay in one canonical range. Only environment-facing
    # actions are transformed into the bounds declared by the action space.
    return lower + 0.5 * (action + 1.0) * (upper - lower)


def sample_normalised_action(
    action_dim: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample a float32 warm-up action uniformly from ``[-1, 1]``."""
    if action_dim <= 0:
        raise ValueError("action_dim must be positive")
    return rng.uniform(-1.0, 1.0, size=action_dim).astype(np.float32)

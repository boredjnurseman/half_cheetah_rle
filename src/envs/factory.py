"""Gymnasium environment construction."""

from typing import Any

import gymnasium as gym
from src.utils.seeding import DEFAULT_SEEDS


def make_env(
    env_id: str,
    seed: int,
    render_mode: str | None = None,
    **kwargs: Any,
) -> gym.Env:
    """Create and seed a fresh Gymnasium environment."""
    env = gym.make(env_id, render_mode=render_mode, **kwargs)
    env.action_space.seed(seed)
    env.reset(seed=seed)
    return env

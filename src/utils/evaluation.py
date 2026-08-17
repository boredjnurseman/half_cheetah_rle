"""Deterministic policy evaluation shared by all agent entry points."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from src.envs.factory import make_env
from src.networks.actor_interface import IActor, IDetermActor, ISoftActor
from src.utils.actions import scale_action


@dataclass(frozen=True)
class EvaluationResult:
    """Per-episode returns and their population summary statistics."""

    returns: tuple[float, ...]
    mean_return: float
    std_return: float


def evaluate_policy(
    rollout: Callable[[int], float],
    episodes: int,
    seed: int,
) -> EvaluationResult:
    """Evaluate a rollout callable with a distinct seed per episode."""
    if episodes <= 0:
        raise ValueError("episodes must be positive")

    returns = tuple(float(rollout(seed + episode)) for episode in range(episodes))
    return EvaluationResult(
        returns=returns,
        mean_return=float(np.mean(returns)),
        std_return=float(np.std(returns)),
    )


def evaluate_actor(
    actor: IActor,
    env_id: str,
    env_kwargs: dict[str, Any],
    action_low: np.ndarray,
    action_high: np.ndarray,
    episodes: int,
    seed: int,
    device: torch.device | str = "cpu",
) -> EvaluationResult:
    """Evaluate an actor deterministically in freshly seeded environments."""
    target_device = torch.device(device)

    def actor_action(actor: IActor, obs: torch.Tensor) -> torch.Tensor:
        if isinstance(actor, ISoftActor):
            action, _ = actor(obs)
        elif isinstance(actor, IDetermActor):
            action = actor(obs)
        else:
            raise TypeError(f"unsupported actor type: {type(actor)}")
        return action
    
    def rollout(episode_seed: int) -> float:
        """Run and close one complete evaluation episode."""
        env = make_env(env_id, episode_seed, **env_kwargs)
        try:
            observation, _ = env.reset(seed=episode_seed)
            episode_return = 0.0
            while True:
                observation_tensor = torch.as_tensor(
                    observation,
                    dtype=torch.float32,
                    device=target_device,
                ).reshape(1, -1)
                with torch.no_grad():
                    action = actor_action(actor, observation_tensor)
                    normalised_action = torch.tanh(action).squeeze(0).cpu().numpy()
                env_action = scale_action(
                    normalised_action,
                    action_low,
                    action_high,
                )
                observation, reward, terminated, truncated, _ = env.step(env_action)
                episode_return += float(reward)

                # Time-limit truncation ends a rollout but is not an MDP terminal
                # transition for replay bootstrapping.
                if terminated or truncated:
                    return episode_return
        finally:
            env.close()

    return evaluate_policy(rollout, episodes, seed)

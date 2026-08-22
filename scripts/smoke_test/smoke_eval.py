"""Deterministic agent evaluation loop for the smoke-test pipeline."""

import argparse
from collections.abc import Callable
from typing import Any

import gymnasium as gym
import numpy as np

from src.envs.wrappers import RewardDecompositionWrapper


def evaluate_agent(
    select_action_fn: Callable[[np.ndarray], np.ndarray],
    env_name: str = "HalfCheetah-v5",
    num_episodes: int = 10,
    base_seed: int = 500336,
) -> list[dict[str, Any]]:
    """Run deterministic evaluation episodes and return their metrics.

    Args:
        select_action_fn: Function mapping an observation array to a deterministic
            greedy action array (exploration noise = 0 for TD3, mean for SAC).
        env_name: Gymnasium environment identifier.
        num_episodes: Number of evaluation episodes to run.
        base_seed: Base random seed for environment reset.

    Returns:
        List of episode metric dicts produced by RewardDecompositionWrapper.
    """
    env = gym.make(env_name)
    env = RewardDecompositionWrapper(env)

    all_metrics: list[dict[str, Any]] = []

    for ep_idx in range(num_episodes):
        # Calculate distinct deterministic seed for each evaluation episode
        ep_seed = base_seed + ep_idx
        obs, info = env.reset(seed=ep_seed)
        terminated = False
        truncated = False

        # Rollout episode step-by-step using greedy deterministic actions
        while not (terminated or truncated):
            action = select_action_fn(obs)
            obs, _, terminated, truncated, info = env.step(action)

        # Collect aggregated episode metrics produced by RewardDecompositionWrapper
        if "episode_metrics" in info:
            all_metrics.append(info["episode_metrics"])

    env.close()

    return all_metrics


def main() -> None:
    """Parse command-line options and run a random-policy evaluation smoke check."""
    parser = argparse.ArgumentParser(description="Evaluate RL agent on Gymnasium environment.")
    parser.add_argument("--env", type=str, default="HalfCheetah-v5", help="Gymnasium environment name")
    parser.add_argument("--episodes", type=int, default=10, help="Number of evaluation episodes")
    parser.add_argument("--seed", type=int, default=500336, help="Evaluation random seed")
    args = parser.parse_args()

    print(f"Running random policy evaluation on {args.env}...")

    # Dummy random policy function for testing evaluation loop standalone
    def random_policy(obs: np.ndarray) -> np.ndarray:
        # HalfCheetah action space has 6 dimensions bounded in [-1, 1]
        return np.random.uniform(-1.0, 1.0, size=(6,)).astype(np.float32)

    metrics = evaluate_agent(
        select_action_fn=random_policy,
        env_name=args.env,
        num_episodes=args.episodes,
        base_seed=args.seed,
    )

    returns = [m["return"] for m in metrics]
    print(f"Evaluation complete across {len(returns)} episodes:")
    print(f"  Mean Return: {np.mean(returns):.2f} +/- {np.std(returns):.2f}")
    if metrics:
        print(f"  Mean Forward Return: {np.mean([m['forward_return'] for m in metrics]):.2f}")
        print(f"  Mean Control Penalty: {np.mean([m['ctrl_return'] for m in metrics]):.2f}")
        print(f"  Mean Velocity: {np.mean([m['mean_velocity'] for m in metrics]):.2f} m/s")


if __name__ == "__main__":
    main()

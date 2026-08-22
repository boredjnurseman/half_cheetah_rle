"""Evaluate a saved SB3 SAC baseline checkpoint deterministically.

Mirrors scripts/eval_checkpoint.py's CLI shape, but loads via SB3's own
SAC.load(...) instead of load_policy_checkpoint(...): the two checkpoint
formats aren't interchangeable (see baselines/sb3/sac_train.py's module
docstring for why). Because SB3's .zip doesn't carry our env_id/env_kwargs
metadata the way our own checkpoints.py format does, this needs the
original --config to recover that context.
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

from src.envs.factory import make_env
from src.utils.training_config import load_training_config


def evaluate_checkpoint(
    config_path: str | Path,
    checkpoint_path: str | Path,
    episodes: int,
    seed: int,
) -> tuple[float, ...]:
    """Load one SB3 checkpoint and evaluate it for complete seeded episodes."""
    if episodes <= 0:
        raise ValueError("episodes must be positive")

    config = load_training_config(config_path)
    env = Monitor(make_env(config.env_id, seed, **config.env_kwargs))
    try:
        model = SAC.load(checkpoint_path, device="cpu")
        returns, _ = evaluate_policy(
            model,
            env,
            n_eval_episodes=episodes,
            deterministic=True,
            return_episode_rewards=True,
        )
    finally:
        env.close()
    return tuple(float(value) for value in returns)


def main() -> int:
    """Parse command-line options, report returns, and enforce a threshold."""
    parser = argparse.ArgumentParser(description="Evaluate an SB3 SAC baseline checkpoint")
    parser.add_argument(
        "--config", type=Path, required=True, help="Same YAML used for training."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--seed", type=int, default=500336)
    args = parser.parse_args()

    returns = evaluate_checkpoint(args.config, args.checkpoint, args.episodes, args.seed)
    mean_return = float(np.mean(returns))
    std_return = float(np.std(returns))
    print(f"returns={returns}")
    print(f"mean_return={mean_return:.3f} std_return={std_return:.3f}")
    return int(args.threshold is not None and mean_return < args.threshold)


if __name__ == "__main__":
    raise SystemExit(main())

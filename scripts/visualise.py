"""Render one deterministic rollout from a saved SAC policy to video."""

import argparse
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

# Direct script execution adds ``scripts/`` rather than the project root to
# Python's import path. Add the root so the documented command can import src.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import imageio.v2 as imageio
import numpy as np

from src.envs.factory import make_env
from src.utils.actions import scale_action
from src.utils.checkpoints import load_policy_checkpoint


def collect_rollout_frames(
    env: Any,
    normalised_policy: Callable[[np.ndarray], np.ndarray],
    seed: int,
) -> tuple[list[np.ndarray], float]:
    """Collect frames and return from one complete deterministic rollout."""
    obs, _ = env.reset(seed=seed)
    frames = [np.asarray(env.render())]
    episode_return = 0.0

    while True:
        # The actor operates in [-1, 1]; scaling belongs only at the environment
        # boundary so replay and optimisation stay in normalised coordinates.
        env_action = scale_action(
            normalised_policy(obs),
            env.action_space.low,
            env.action_space.high,
        )
        obs, reward, terminated, truncated, _ = env.step(env_action)
        frames.append(np.asarray(env.render()))
        episode_return += float(reward)
        if terminated or truncated:
            return frames, episode_return


def main() -> int:
    """Parse command-line options and encode one policy rollout as MP4."""
    parser = argparse.ArgumentParser(description="Visualise a saved SAC policy")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=500336)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.fps <= 0:
        parser.error("--fps must be positive")

    policy = load_policy_checkpoint(args.checkpoint, args.device)
    env_kwargs = dict(policy.env_kwargs)
    env_kwargs.pop("render_mode", None)
    env = make_env(
        policy.env_id,
        args.seed,
        render_mode="rgb_array",
        **env_kwargs,
    )
    try:
        frames, episode_return = collect_rollout_frames(
            env,
            policy.select_action,
            args.seed,
        )
    finally:
        env.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(args.output, frames, fps=args.fps)
    print(f"output={args.output} episode_return={episode_return:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

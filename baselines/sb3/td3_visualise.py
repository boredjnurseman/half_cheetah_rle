"""Render deterministic SB3 TD3 baseline rollouts to one or several videos.

Mirrors scripts/td3_train.py's checkpoint conventions, with two differences:
milestone files are matched as `.zip` (SB3's native format) not `.pt`, and
the rollout does NOT call scale_action — SB3's model.predict() already
returns actions in the environment's real bounds, unlike our own
TD3Agent.select_action, which returns a normalised [-1, 1] action that
scale_action then rescales. Rescaling an already-rescaled SB3 action here
would silently produce wrong actions, so this rollout is deliberately not
shared code with the original.
"""

import argparse
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import imageio.v2 as imageio
import numpy as np
from stable_baselines3 import TD3

from src.envs.factory import make_env
from src.utils.training_config import load_training_config

_MILESTONE_PATTERN = re.compile(r"^step-(\d+)\.zip$")


def discover_milestone_checkpoints(directory: str | Path) -> tuple[tuple[int, Path], ...]:
    """Return milestone checkpoint steps and paths in numeric order."""
    source = Path(directory)
    if not source.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {source}")

    discovered: list[tuple[int, Path]] = []
    seen: set[int] = set()
    for path in source.iterdir():
        match = _MILESTONE_PATTERN.fullmatch(path.name)
        if match is None:
            continue
        step = int(match.group(1))
        if step in seen:
            raise ValueError(f"Duplicate milestone step: {step}")
        seen.add(step)
        discovered.append((step, path))

    if not discovered:
        raise ValueError(f"No milestone checkpoints found in: {source}")
    return tuple(sorted(discovered))


def video_output_path(output_dir: str | Path, checkpoint: str | Path) -> Path:
    """Map one checkpoint filename to its MP4 output path."""
    return Path(output_dir) / f"{Path(checkpoint).stem}.mp4"


def render_checkpoint(
    checkpoint: str | Path,
    output: str | Path,
    seed: int,
    fps: int,
    env_id: str,
    env_kwargs: dict,
) -> float:
    """Render one SB3 checkpoint, write its MP4, and return the episode return."""
    if fps <= 0:
        raise ValueError("fps must be positive")

    model = TD3.load(checkpoint, device="cpu")
    env = make_env(env_id, seed, render_mode="rgb_array", **env_kwargs)
    try:
        observation, _ = env.reset(seed=seed)
        frames = [np.asarray(env.render())]
        episode_return = 0.0
        while True:
            # deterministic=True: no exploration action_noise, matching
            # our own policy.select_action(deterministic=True) convention.
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, _ = env.step(action)
            frames.append(np.asarray(env.render()))
            episode_return += float(reward)
            if terminated or truncated:
                break
    finally:
        env.close()

    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(destination, frames, fps=fps)
    return episode_return


def _parse_args() -> argparse.Namespace:
    """Parse and cross-validate single or milestone-directory CLI modes."""
    parser = argparse.ArgumentParser(
        description="Visualise one SB3 TD3 baseline checkpoint or a milestone directory"
    )
    parser.add_argument(
        "--config", type=Path, required=True, help="Same YAML used for training."
    )
    checkpoint_group = parser.add_mutually_exclusive_group(required=True)
    checkpoint_group.add_argument("--checkpoint", type=Path)
    checkpoint_group.add_argument("--checkpoint-dir", type=Path)
    output_group = parser.add_mutually_exclusive_group(required=True)
    output_group.add_argument("--output", type=Path)
    output_group.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int, default=500336)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    if args.fps <= 0:
        parser.error("--fps must be positive")
    if (args.checkpoint is None) != (args.output is None):
        parser.error("--checkpoint requires --output")
    if (args.checkpoint_dir is None) != (args.output_dir is None):
        parser.error("--checkpoint-dir requires --output-dir")
    return args


def main() -> int:
    """Render one checkpoint or every numerically ordered policy milestone."""
    args = _parse_args()
    config = load_training_config(args.config)

    if args.checkpoint is not None:
        episode_return = render_checkpoint(
            args.checkpoint,
            args.output,
            args.seed,
            args.fps,
            config.env_id,
            config.env_kwargs,
        )
        print(f"output={args.output} episode_return={episode_return:.3f}")
        return 0

    for _, checkpoint in discover_milestone_checkpoints(args.checkpoint_dir):
        output = video_output_path(args.output_dir, checkpoint)
        episode_return = render_checkpoint(
            checkpoint,
            output,
            args.seed,
            args.fps,
            config.env_id,
            config.env_kwargs,
        )
        print(f"output={output} episode_return={episode_return:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Render deterministic checkpoint rollouts to one or several videos.

Works for any checkpoint produced by this project's own training scripts
(SAC or TD3) -- `load_policy_checkpoint` and `LoadedPolicy.select_action`
both dispatch on the checkpoint's own actor type, so nothing here is
SAC-specific despite that having been the only algorithm when this was
first written.
"""

import argparse
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

# Direct script execution adds ``scripts/`` rather than the repository root to
# Python's import path. Add the root so the documented command can import src.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import imageio.v2 as imageio
import numpy as np

from src.envs.factory import make_env
from src.utils.checkpoints import load_policy_checkpoint
from src.utils.normalised_actions import scale_action

_MILESTONE_PATTERN = re.compile(r"^step-(\d+)\.pt$")


def discover_milestone_checkpoints(
    directory: str | Path,
) -> tuple[tuple[int, Path], ...]:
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


def collect_rollout_frames(
    env: Any,
    normalised_policy: Callable[[np.ndarray], np.ndarray],
    seed: int,
) -> tuple[list[np.ndarray], float]:
    """Collect frames and return from one complete deterministic rollout."""
    observation, _ = env.reset(seed=seed)
    frames = [np.asarray(env.render())]
    episode_return = 0.0

    while True:
        env_action = scale_action(
            normalised_policy(observation),
            env.action_space.low,
            env.action_space.high,
        )
        observation, reward, terminated, truncated, _ = env.step(env_action)
        frames.append(np.asarray(env.render()))
        episode_return += float(reward)
        if terminated or truncated:
            return frames, episode_return


def render_checkpoint(
    checkpoint: str | Path,
    output: str | Path,
    seed: int,
    fps: int,
    device: str,
) -> float:
    """Render one checkpoint, write its MP4, and return the episode return."""
    if fps <= 0:
        raise ValueError("fps must be positive")

    policy = load_policy_checkpoint(checkpoint, device)
    env_kwargs = dict(policy.env_kwargs)
    env_kwargs.pop("render_mode", None)
    env = make_env(
        policy.env_id,
        seed,
        render_mode="rgb_array",
        **env_kwargs,
    )
    try:
        frames, episode_return = collect_rollout_frames(
            env,
            policy.select_action,
            seed,
        )
    finally:
        env.close()

    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(destination, frames, fps=fps)
    return episode_return


def _parse_args() -> argparse.Namespace:
    """Parse and cross-validate single or milestone-directory CLI modes."""
    parser = argparse.ArgumentParser(
        description="Visualise one policy checkpoint or a directory of milestones"
    )
    checkpoint_group = parser.add_mutually_exclusive_group(required=True)
    checkpoint_group.add_argument("--checkpoint", type=Path)
    checkpoint_group.add_argument("--checkpoint-dir", type=Path)
    output_group = parser.add_mutually_exclusive_group(required=True)
    output_group.add_argument("--output", type=Path)
    output_group.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int, default=500336)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--device", default="cpu")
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
    if args.checkpoint is not None:
        episode_return = render_checkpoint(
            args.checkpoint,
            args.output,
            args.seed,
            args.fps,
            args.device,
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
            args.device,
        )
        print(f"output={output} episode_return={episode_return:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

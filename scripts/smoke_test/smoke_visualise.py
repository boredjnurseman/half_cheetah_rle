"""Deterministic agent rollout video renderer for the smoke-test pipeline."""

import argparse
from collections.abc import Callable
from pathlib import Path

import gymnasium as gym
import numpy as np

try:
    import imageio
except ImportError:
    imageio = None

from src.envs.wrappers import RewardDecompositionWrapper


def render_agent_rollout(
    select_action_fn: Callable[[np.ndarray], np.ndarray],
    video_path: str | Path,
    env_name: str = "HalfCheetah-v5",
    seed: int = 500336,
    fps: int = 30,
) -> None:
    """Render one deterministic rollout episode and save it as an .mp4 video.

    Args:
        select_action_fn: Function mapping an observation array to a deterministic
            greedy action array (exploration noise = 0 for TD3, mean for SAC).
        video_path: Target path for the saved .mp4 video.
        env_name: Gymnasium environment identifier.
        seed: Random seed for the rendered episode.
        fps: Frames per second for the saved video.
    """
    env = gym.make(env_name, render_mode="rgb_array")
    env = RewardDecompositionWrapper(env)

    try:
        obs, _ = env.reset(seed=seed)
        # Capture the initial t=0 frame so the video includes the reset pose.
        frame = env.render()
        recorded_frames = [frame] if isinstance(frame, np.ndarray) else []
        terminated = False
        truncated = False

        while not (terminated or truncated):
            action = select_action_fn(obs)
            obs, _, terminated, truncated, _ = env.step(action)
            frame = env.render()
            if isinstance(frame, np.ndarray):
                recorded_frames.append(frame)
    finally:
        env.close()

    if not recorded_frames:
        print("No frames were rendered; skipping video encoding.")
        return

    out_path = Path(video_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if imageio is not None:
        imageio.mimsave(str(out_path), recorded_frames, fps=fps)  # type: ignore[call-arg, arg-type]
        print(f"Saved rollout video to: {out_path}")
    else:
        print("imageio package not available; skipping video encoding.")


def main() -> None:
    """Parse command-line options and render a random-policy rollout video."""
    parser = argparse.ArgumentParser(description="Render an RL agent rollout to video.")
    parser.add_argument("--env", type=str, default="HalfCheetah-v5", help="Gymnasium environment name")
    parser.add_argument("--seed", type=int, default=500336, help="Rollout random seed")
    parser.add_argument("--video-out", type=str, default="logs/videos/eval_rollout.mp4", help="Path for rollout video")
    parser.add_argument("--fps", type=int, default=30, help="Frames per second for the saved video")
    args = parser.parse_args()

    print(f"Rendering random policy rollout on {args.env}...")

    # Dummy random policy function for testing rollout rendering standalone
    def random_policy(obs: np.ndarray) -> np.ndarray:
        # HalfCheetah action space has 6 dimensions bounded in [-1, 1]
        return np.random.uniform(-1.0, 1.0, size=(6,)).astype(np.float32)

    render_agent_rollout(
        select_action_fn=random_policy,
        video_path=args.video_out,
        env_name=args.env,
        seed=args.seed,
        fps=args.fps,
    )


if __name__ == "__main__":
    main()

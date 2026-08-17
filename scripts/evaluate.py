"""Deterministic agent evaluation loop and rollout video renderer."""

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

try:
    import imageio
except ImportError:
    imageio = None

from src.envs.wrappers import RewardDecompositionWrapper


def evaluate_agent(
    select_action_fn: Callable[[np.ndarray], np.ndarray],
    env_name: str = "HalfCheetah-v5",
    num_episodes: int = 10,
    base_seed: int = 500336,
    video_path: str | Path | None = None,
    fps: int = 30,
) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
    """Run deterministic evaluation episodes and optionally render rollout video.

    Args:
        select_action_fn: Function mapping an observation array to a deterministic
            greedy action array (exploration noise = 0 for DDPG, mean for SAC).
        env_name: Gymnasium environment identifier.
        num_episodes: Number of evaluation episodes to run.
        base_seed: Base random seed for environment reset.
        video_path: If provided, renders and saves the first episode as an .mp4 video.
        fps: Frames per second for the saved rollout video.

    Returns:
        Tuple of (list of episode metric dicts, list of rendered RGB frames).
    """
    render_mode = "rgb_array" if video_path is not None else None
    env = gym.make(env_name, render_mode=render_mode)
    env = RewardDecompositionWrapper(env)

    all_metrics: list[dict[str, Any]] = []
    recorded_frames: list[np.ndarray] = []

    for ep_idx in range(num_episodes):
        # Calculate distinct deterministic seed for each evaluation episode
        ep_seed = base_seed + ep_idx
        obs, info = env.reset(seed=ep_seed)
        terminated = False
        truncated = False

        # Capture initial t=0 frame for Episode 1 video recording if requested
        if ep_idx == 0 and video_path is not None and render_mode == "rgb_array":
            frame = env.render()
            if isinstance(frame, np.ndarray):
                recorded_frames.append(frame)

        # Rollout episode step-by-step using greedy deterministic actions
        while not (terminated or truncated):
            action = select_action_fn(obs)
            obs, _, terminated, truncated, info = env.step(action)

            # Capture rendered 3D camera frame for Episode 1
            if ep_idx == 0 and video_path is not None and render_mode == "rgb_array":
                frame = env.render()
                if isinstance(frame, np.ndarray):
                    recorded_frames.append(frame)

        # Collect aggregated episode metrics produced by RewardDecompositionWrapper
        if "episode_metrics" in info:
            all_metrics.append(info["episode_metrics"])

    env.close()

    # Save captured frames to .mp4 video clip using imageio-ffmpeg
    if video_path is not None and recorded_frames:
        out_path = Path(video_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if imageio is not None:
            imageio.mimsave(str(out_path), recorded_frames, fps=fps)  # type: ignore[call-arg, arg-type]
            print(f"Saved evaluation rollout video to: {out_path}")
        else:
            print("imageio package not available; skipping video encoding.")

    return all_metrics, recorded_frames


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate RL agent on Gymnasium environment.")
    parser.add_argument("--env", type=str, default="HalfCheetah-v5", help="Gymnasium environment name")
    parser.add_argument("--episodes", type=int, default=10, help="Number of evaluation episodes")
    parser.add_argument("--seed", type=int, default=500336, help="Evaluation random seed")
    parser.add_argument("--video-out", type=str, default="logs/videos/eval_rollout.mp4", help="Path for rollout video")
    args = parser.parse_args()

    print(f"Running random policy evaluation on {args.env}...")

    # Dummy random policy function for testing evaluation loop standalone
    def random_policy(obs: np.ndarray) -> np.ndarray:
        # HalfCheetah action space has 6 dimensions bounded in [-1, 1]
        return np.random.uniform(-1.0, 1.0, size=(6,)).astype(np.float32)

    metrics, frames = evaluate_agent(
        select_action_fn=random_policy,
        env_name=args.env,
        num_episodes=args.episodes,
        base_seed=args.seed,
        video_path=args.video_out,
    )

    returns = [m["return"] for m in metrics]
    print(f"Evaluation complete across {len(returns)} episodes:")
    print(f"  Mean Return: {np.mean(returns):.2f} +/- {np.std(returns):.2f}")
    if metrics:
        print(f"  Mean Forward Return: {np.mean([m['forward_return'] for m in metrics]):.2f}")
        print(f"  Mean Control Penalty: {np.mean([m['ctrl_return'] for m in metrics]):.2f}")
        print(f"  Mean Velocity: {np.mean([m['mean_velocity'] for m in metrics]):.2f} m/s")

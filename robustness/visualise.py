"""Render a deterministic checkpoint rollout under a constant headwind.

The actor and action scaling match the normal evaluation path. The only
changed component is the environment dynamics supplied by
``HalfCheetahWindWrapper``; one rendered frame is captured per environment
step and annotated with the applied force.
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from robustness.wind import make_windy_env
from src.utils.checkpoints import load_policy_checkpoint
from src.utils.normalised_actions import scale_action

_WIND_COLOUR = (220, 30, 30)


def _draw_wind_indicator(frame: np.ndarray, wind_force_n: float) -> np.ndarray:
    """Overlay a leftward force arrow and label on one rendered frame.

    The arrow follows the ``-x`` headwind direction used by the wrapper. A
    non-positive force leaves baseline frames unannotated; positive-force
    frames are returned as a new array.
    """
    if wind_force_n <= 0:
        return frame

    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    height, width = frame.shape[:2]

    # Scale the overlay from the frame size so it remains legible at other
    # render resolutions.
    arrow_y = round(height * 0.12)
    tail_x = round(width * 0.62)
    head_x = round(width * 0.30)
    head_size = round(width * 0.025)
    line_width = max(2, round(width * 0.01))

    draw.line([(tail_x, arrow_y), (head_x, arrow_y)], fill=_WIND_COLOUR, width=line_width)
    draw.polygon(
        [
            (head_x, arrow_y),
            (head_x + head_size, arrow_y - head_size),
            (head_x + head_size, arrow_y + head_size),
        ],
        fill=_WIND_COLOUR,
    )

    font = ImageFont.load_default(size=round(height * 0.06))
    draw.text(
        (head_x, arrow_y + head_size + 4),
        f"WIND {wind_force_n:.0f}N",
        fill=_WIND_COLOUR,
        font=font,
    )

    return np.asarray(image)


def render_windy_checkpoint(
    checkpoint: str | Path,
    output: str | Path,
    wind_force_n: float,
    seed: int,
    fps: int,
    device: str = "cpu",
) -> tuple[float, bool]:
    """Render one checkpoint's rollout under a constant headwind.

    Returns ``(episode_return, simulation_unstable)``. This mirrors
    ``robustness/sweep.py``'s ``rollout_one_episode`` so a caller can tell
    whether the resulting video shows a severe but valid outcome or one cut
    short by simulator instability.
    """
    if fps <= 0:
        raise ValueError("fps must be positive")

    policy = load_policy_checkpoint(checkpoint, device)
    env = make_windy_env(
        seed=seed,
        wind_force_n=wind_force_n,
        render_mode="rgb_array",
        env_id=policy.env_id,
        **policy.env_kwargs,
    )
    try:
        observation, _ = env.reset(seed=seed)
        frames = [_draw_wind_indicator(np.asarray(env.render()), wind_force_n)]
        episode_return = 0.0
        simulation_unstable = False
        done = False
        while not done:
            action = scale_action(
                policy.select_action(observation),
                policy.action_low,
                policy.action_high,
            )
            observation, reward, terminated, truncated, info = env.step(action)
            frames.append(_draw_wind_indicator(np.asarray(env.render()), wind_force_n))
            episode_return += float(reward)
            simulation_unstable = info["simulation_unstable"]
            done = terminated or truncated
    finally:
        env.close()

    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Put the MP4 index first so embedded players can start without a full
    # download.
    imageio.mimsave(destination, frames, fps=fps, output_params=["-movflags", "+faststart"])
    return episode_return, simulation_unstable


def main() -> int:
    """Parse command-line options and render one windy rollout to video."""
    parser = argparse.ArgumentParser(
        description="Render a checkpoint's rollout under a constant headwind"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--wind-force", type=float, required=True, help="Headwind force in Newtons."
    )
    parser.add_argument("--seed", type=int, default=500336)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    episode_return, simulation_unstable = render_windy_checkpoint(
        args.checkpoint, args.output, args.wind_force, args.seed, args.fps, args.device
    )
    print(
        f"output={args.output} episode_return={episode_return:.3f} "
        f"simulation_unstable={simulation_unstable}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Evaluate a trained SAC checkpoint across the calibrated wind sweep.

The ``sweep`` function combines a 0 N baseline with the 10, 20, 30, 40, and
50 N levels returned by ``build_wind_levels``. The policy is rolled out for
``episodes`` seeded episodes per level; mean return is the primary degradation
metric. Episodes flagged by MuJoCo as numerically unstable are excluded from
the mean and counted separately.

CSV and TensorBoard results are written below the checkpoint's run directory.
The wind force is used as the logged step, so the resulting scalar series can
be plotted directly as return against perturbation strength.
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from robustness.wind import WindLevel, build_wind_levels, make_windy_env
from src.utils.checkpoints import LoadedPolicy, load_policy_checkpoint
from src.utils.log_metrics import MetricsWriter, run_already_completed
from src.utils.normalised_actions import scale_action

# Register one dashboard per run. The margin chart needs explicit lower and
# upper scalars; the separation chart remains empty until its standalone
# tool writes data into the same TensorBoard directory. `add_custom_scalars`
# is one-shot per SummaryWriter, so separation.py only adds scalar data.
_CUSTOM_SCALARS_LAYOUT = {
    "Wind Sweep": {
        "Return vs Wind Force": [
            "Margin",
            [
                "wind_sweep/mean_return",
                "wind_sweep/mean_return_lower",
                "wind_sweep/mean_return_upper",
            ],
        ],
    },
    "Log Separation": {
        "Torso X Log-Separation by Wind Level": [
            "Multiline",
            ["log_x_separation/.*"],
        ],
    },
}


def rollout_one_episode(
    policy: LoadedPolicy,
    wind_force_n: float,
    seed: int,
) -> tuple[float, bool]:
    """Run one deterministic episode and return its return and status flag.

    If MuJoCo reports instability, the partial return is still returned but
    the flag lets ``evaluate_level`` exclude the episode from its summary.
    """
    env = make_windy_env(
        seed=seed,
        wind_force_n=wind_force_n,
        env_id=policy.env_id,
        **policy.env_kwargs,
    )
    try:
        observation, _ = env.reset(seed=seed)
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
            episode_return += float(reward)
            simulation_unstable = info["simulation_unstable"]
            done = terminated or truncated
        return episode_return, simulation_unstable
    finally:
        env.close()


def evaluate_level(
    policy: LoadedPolicy,
    wind_force_n: float,
    episodes: int,
    seed: int,
) -> dict[str, float]:
    """Summarise ``episodes`` seeded rollouts at one wind level.

    Episodes use seeds ``seed`` through ``seed + episodes - 1``. Flagged
    episodes are omitted from the return statistics, while valid and unstable
    counts are reported separately.

    ``mean_return_lower`` and ``mean_return_upper`` are also reported as
    ``mean_return +/- std_return`` for TensorBoard's ``Margin`` chart. The
    chart needs the band's edges logged as separate scalars. See ``sweep``'s
    custom-scalars layout.
    """
    returns: list[float] = []
    n_unstable = 0
    for episode in range(episodes):
        episode_return, unstable = rollout_one_episode(
            policy, wind_force_n, seed + episode
        )
        if unstable:
            n_unstable += 1
            continue
        returns.append(episode_return)

    mean_return = float(np.mean(returns)) if returns else float("nan")
    std_return = float(np.std(returns)) if returns else float("nan")
    return {
        "mean_return": mean_return,
        "std_return": std_return,
        "mean_return_lower": mean_return - std_return,
        "mean_return_upper": mean_return + std_return,
        "n_valid_episodes": float(len(returns)),
        "n_unstable_episodes": float(n_unstable),
    }


def sweep(checkpoint_path: Path, episodes: int, seed: int) -> None:
    """Evaluate one checkpoint at 0 N and every configured wind level."""
    run_dir = checkpoint_path.resolve().parent.parent
    csv_path = run_dir / "robustness" / "wind_sweep.csv"
    tensorboard_dir = run_dir / "robustness" / "tensorboard"

    baseline = WindLevel(force_n=0.0, body_weight_fraction=0.0)
    levels = (baseline, *build_wind_levels())
    highest_level_step = round(max(level.force_n for level in levels))

    if run_already_completed(csv_path, highest_level_step, category="wind_sweep"):
        print(f"skip: {run_dir} wind sweep already completed")
        return

    # Avoid loading the actor when the output already contains the final level.
    policy = load_policy_checkpoint(checkpoint_path)

    with MetricsWriter(csv_path, tensorboard_dir) as writer:
        writer.configure_custom_scalars(_CUSTOM_SCALARS_LAYOUT)
        for level in levels:
            summary = evaluate_level(policy, level.force_n, episodes, seed)
            writer.log("wind_sweep", round(level.force_n), summary)
            print(
                f"{level.force_n:>5.1f}N ({level.body_weight_fraction:.3f}x body "
                f"weight): mean_return={summary['mean_return']:.1f} "
                f"valid={int(summary['n_valid_episodes'])}/{episodes} "
                f"unstable={int(summary['n_unstable_episodes'])}"
            )


def main() -> None:
    """Parse command-line options and run the wind-robustness sweep."""
    parser = argparse.ArgumentParser(
        description="Evaluate a trained SAC checkpoint's robustness to headwind"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=500336)
    args = parser.parse_args()

    sweep(args.checkpoint, args.episodes, args.seed)


if __name__ == "__main__":
    main()

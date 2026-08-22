"""Track torso-position separation between baseline and windy rollouts.

The baseline and perturbed trajectories use the same seed and deterministic
actor, so their initial states and actions are matched until the wind changes
the dynamics. At each shared timestep the module records
``log(|x_wind - x_baseline| + epsilon)``. This reuses a standard
log-separation measure, but it is not a Lyapunov exponent: the difference is
in forcing rather than initial conditions.

Torso x-position is used because HalfCheetah's reward is based on forward
x-velocity. The metric therefore follows the task-relevant displacement
instead of combining state variables with different units and scales.
The position is read directly from MuJoCo's ``data.qpos[0]`` field.
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from robustness.wind import build_wind_levels, make_windy_env
from src.utils.checkpoints import LoadedPolicy, load_policy_checkpoint
from src.utils.log_metrics import MetricsWriter
from src.utils.normalised_actions import scale_action

# Both trajectories coincide at t=0, so the floor prevents log(0) there.
_EPSILON = 1e-6


def rollout_x_positions(
    policy: LoadedPolicy,
    wind_force_n: float,
    seed: int,
) -> tuple[np.ndarray, bool]:
    """Return the torso x-position after reset and after each valid step.

    The rollout stops on termination, truncation, or simulator instability.
    Including the post-reset position aligns the two trajectories at t=0.

    If MuJoCo flags a step unstable (`info["simulation_unstable"]`, set by
    `HalfCheetahWindWrapper.step`), that step's position is dropped rather
    than appended: it reflects a clamped, physically meaningless state, not
    real dynamics, and would otherwise silently distort the tail of any
    log-separation curve computed from it. The returned bool reports
    whether this happened, so `separation_sweep` can flag a
    truncated/unstable curve instead of treating it as a complete one.
    """
    env = make_windy_env(
        seed=seed,
        wind_force_n=wind_force_n,
        env_id=policy.env_id,
        **policy.env_kwargs,
    )
    try:
        observation, _ = env.reset(seed=seed)
        # Keep the reset position so both trajectories have an explicit t=0.
        positions = [float(env.unwrapped.data.qpos[0])]
        done = False
        simulation_unstable = False
        while not done:
            action = scale_action(
                policy.select_action(observation),
                policy.action_low,
                policy.action_high,
            )
            observation, _reward, terminated, truncated, info = env.step(action)
            simulation_unstable = info["simulation_unstable"]
            if not simulation_unstable:
                positions.append(float(env.unwrapped.data.qpos[0]))
            done = terminated or truncated
    finally:
        env.close()
    return np.array(positions), simulation_unstable


def compute_log_separation(
    baseline_positions: np.ndarray,
    windy_positions: np.ndarray,
) -> np.ndarray:
    """Return log-separation at each timestep shared by both trajectories.

    If one trajectory ends early, both arrays are truncated to the shorter
    length before the difference is calculated.
    """
    length = min(len(baseline_positions), len(windy_positions))
    difference = np.abs(windy_positions[:length] - baseline_positions[:length])
    return np.log(difference + _EPSILON)


def separation_sweep(checkpoint_path: Path, seed: int) -> None:
    """Compute and log the log-separation curve for every calibrated wind level."""
    policy = load_policy_checkpoint(checkpoint_path)
    run_dir = checkpoint_path.resolve().parent.parent
    csv_path = run_dir / "robustness" / "x_separation.csv"
    tensorboard_dir = run_dir / "robustness" / "tensorboard"

    baseline_positions, baseline_unstable = rollout_x_positions(policy, 0.0, seed)
    if baseline_unstable:
        print("WARNING: 0.0N baseline rollout itself hit simulator instability.")

    with MetricsWriter(csv_path, tensorboard_dir) as writer:
        for level in build_wind_levels():
            windy_positions, windy_unstable = rollout_x_positions(
                policy, level.force_n, seed
            )
            log_separation = compute_log_separation(baseline_positions, windy_positions)

            metric_name = f"{round(level.force_n)}N"
            for t, value in enumerate(log_separation):
                writer.log("log_x_separation", t, {metric_name: float(value)})
            writer.log(
                "separation_status", 0, {f"{metric_name}_unstable": float(windy_unstable)}
            )

            status = " [UNSTABLE -- final point dropped]" if windy_unstable else ""
            print(
                f"{level.force_n:>5.1f}N: {len(log_separation)} steps, "
                f"final log-separation={log_separation[-1]:.2f}, "
                f"peak={log_separation.max():.2f} at t={int(log_separation.argmax())}"
                f"{status}"
            )


def main() -> None:
    """Parse command-line options and run the log-separation sweep."""
    parser = argparse.ArgumentParser(
        description="Log-separation of torso x-position between windy and baseline rollouts"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=500336)
    args = parser.parse_args()

    separation_sweep(args.checkpoint, args.seed)


if __name__ == "__main__":
    main()

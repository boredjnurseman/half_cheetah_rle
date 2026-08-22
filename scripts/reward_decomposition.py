"""Batch-evaluate final policies and export reward-decomposition results.

Run this from the repository root, where the project source is available, then
point the statistical-analysis notebook at the exported directory. This keeps
private-repository authentication out of Colab whilst retaining the exact actor
and environment implementations used during training.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

# Direct script execution adds ``scripts/`` rather than the repository root to
# Python's import path. Add the root so the documented command can import src.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.envs.factory import make_env
from src.envs.wrappers import RewardDecompositionWrapper
from src.utils.checkpoints import load_policy_checkpoint
from src.utils.normalised_actions import scale_action

RUN_NAME_PATTERN = re.compile(
    r"^(?P<algorithm>sac|td3)_"
    r"(?P<replay>uniform|prioritised|prioritized)_"
    r"(?P<activation>relu|silu|hardtanh|tanh)_"
    r"(?P<seed>[0-9]+)$"
)

ACTIVATION_PROPERTIES = {
    "relu": {"smoothness": "non-smooth", "boundedness": "unbounded"},
    "silu": {"smoothness": "smooth", "boundedness": "unbounded"},
    "tanh": {"smoothness": "smooth", "boundedness": "bounded"},
    "hardtanh": {"smoothness": "non-smooth", "boundedness": "bounded"},
}

METADATA_COLUMNS = [
    "run_id",
    "algorithm",
    "replay",
    "activation",
    "smoothness",
    "boundedness",
    "seed",
]

OUTPUT_FILENAMES = {
    "episodes": "reward_decomposition_episodes.csv",
    "runs": "reward_decomposition_runs.csv",
    "seed_algorithm": "reward_decomposition_seed_algorithm.csv",
    "algorithm_summary": "reward_decomposition_algorithm_summary.csv",
    "validation": "reward_decomposition_validation.csv",
}


@dataclass(frozen=True)
class RewardDecompositionOutputs:
    """Tables produced by the reward-decomposition aggregation stage."""

    runs: pd.DataFrame
    seed_algorithm: pd.DataFrame
    algorithm_summary: pd.DataFrame
    validation: pd.DataFrame


def parse_run_metadata(run_id: str) -> dict[str, object]:
    """Parse one factorial run-directory name into validated metadata."""
    match = RUN_NAME_PATTERN.fullmatch(run_id)
    if match is None:
        raise ValueError(
            f"Run directory '{run_id}' does not match the expected custom "
            "SAC/TD3 factorial naming convention."
        )
    groups = match.groupdict()
    activation = groups["activation"]
    return {
        "run_id": run_id,
        "algorithm": groups["algorithm"],
        "replay": groups["replay"].replace("prioritized", "prioritised"),
        "activation": activation,
        **ACTIVATION_PROPERTIES[activation],
        "seed": int(groups["seed"]),
    }


def discover_checkpoint_manifest(
    experiments_root: str | Path,
    expected_step: int = 100_000,
) -> pd.DataFrame:
    """Discover exactly one requested milestone checkpoint per encoded run."""
    root = Path(experiments_root).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"Experiments root was not found: {root}")
    if expected_step < 0:
        raise ValueError("expected_step must be non-negative")

    checkpoint_name = f"step-{expected_step:06d}.pt"
    records = []
    for checkpoint in root.rglob(checkpoint_name):
        if (
            checkpoint.parent.name != "milestones"
            or checkpoint.parent.parent.name != "checkpoints"
        ):
            continue
        run_id = checkpoint.parents[2].name
        records.append({
            **parse_run_metadata(run_id),
            "checkpoint_path": str(checkpoint.resolve()),
        })

    if not records:
        raise FileNotFoundError(
            f"No {checkpoint_name} files were found below {root}."
        )

    manifest = pd.DataFrame(records).sort_values("run_id").reset_index(drop=True)
    duplicate_runs = manifest.loc[
        manifest.duplicated("run_id", keep=False), "run_id"
    ].unique()
    if len(duplicate_runs):
        raise ValueError(
            "More than one final checkpoint was found for run(s): "
            f"{sorted(duplicate_runs)}"
        )
    return manifest


def bootstrap_mean_interval(
    values: pd.Series,
    n_bootstrap: int = 5_000,
    random_seed: int = 500336,
) -> tuple[float, float, float]:
    """Return the mean and a percentile seed-bootstrap interval."""
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be positive")
    array = values.dropna().to_numpy(dtype=float)
    if not len(array):
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(random_seed)
    sampled = rng.choice(array, size=(n_bootstrap, len(array)), replace=True)
    bootstrap_means = sampled.mean(axis=1)
    return (
        float(array.mean()),
        float(np.percentile(bootstrap_means, 2.5)),
        float(np.percentile(bootstrap_means, 97.5)),
    )


def evaluate_checkpoint_reward_components(
    checkpoint_path: str | Path,
    episodes: int,
    seed: int,
    expected_step: int = 100_000,
    device: torch.device | str = "cpu",
) -> list[dict[str, float | int]]:
    """Reconstruct one policy and retain both episode reward components."""
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    policy = load_policy_checkpoint(checkpoint_path, device=device)
    if policy.step != expected_step:
        raise ValueError(
            f"{checkpoint_path} contains step {policy.step}, not {expected_step}."
        )

    records = []
    for episode in range(episodes):
        episode_seed = int(seed) + episode
        env = RewardDecompositionWrapper(
            make_env(policy.env_id, episode_seed, **policy.env_kwargs)
        )
        try:
            observation, _ = env.reset(seed=episode_seed)
            done = False
            final_info: dict[str, object] = {}
            while not done:
                normalised_action = policy.select_action(observation)
                action = scale_action(
                    normalised_action,
                    policy.action_low,
                    policy.action_high,
                )
                observation, _, terminated, truncated, final_info = env.step(action)
                done = terminated or truncated

            metrics = final_info.get("episode_metrics")
            if not isinstance(metrics, dict):
                raise TypeError(
                    "RewardDecompositionWrapper produced no episode metrics."
                )
            total = float(metrics["return"])
            forward = float(metrics["forward_return"])
            control = float(metrics["ctrl_return"])
            if not np.isclose(total, forward + control, rtol=0.0, atol=1e-6):
                raise AssertionError(
                    "Episode reward did not equal forward reward plus control reward."
                )
            records.append({
                "episode": episode,
                "episode_seed": episode_seed,
                "total_return": total,
                "forward_return": forward,
                "control_return": control,
                "absolute_control_penalty": -control,
                "episode_length": int(metrics["length"]),
                "logged_final_return": policy.mean_return,
            })
        finally:
            env.close()
    return records


def summarise_reward_decomposition(
    episodes: pd.DataFrame,
    n_bootstrap: int = 5_000,
    reconciliation_tolerance: float = 1e-3,
) -> RewardDecompositionOutputs:
    """Aggregate episodes by run and seed, then validate logged returns."""
    required_columns = {
        *METADATA_COLUMNS,
        "episode",
        "total_return",
        "forward_return",
        "control_return",
        "absolute_control_penalty",
        "logged_final_return",
    }
    missing_columns = required_columns.difference(episodes.columns)
    if missing_columns:
        raise ValueError(
            f"Episode results lack required columns: {sorted(missing_columns)}"
        )
    if episodes.empty:
        raise ValueError("Episode results are empty")
    if reconciliation_tolerance < 0:
        raise ValueError("reconciliation_tolerance must be non-negative")

    optional_aggregations = {}
    if "checkpoint_path" in episodes:
        optional_aggregations["checkpoint_path"] = ("checkpoint_path", "first")

    runs = (
        episodes.groupby(METADATA_COLUMNS, as_index=False, observed=True)
        .agg(
            mean_total_return=("total_return", "mean"),
            mean_forward_return=("forward_return", "mean"),
            mean_control_return=("control_return", "mean"),
            mean_absolute_control_penalty=("absolute_control_penalty", "mean"),
            logged_final_return=("logged_final_return", "first"),
            n_logged_returns=("logged_final_return", "nunique"),
            n_episodes=("episode", "size"),
            **optional_aggregations,
        )
        .sort_values("run_id")
        .reset_index(drop=True)
    )
    if runs["n_logged_returns"].ne(1).any():
        raise ValueError("A run contained inconsistent logged final returns.")
    runs = runs.drop(columns="n_logged_returns")
    runs["return_difference"] = (
        runs["mean_total_return"] - runs["logged_final_return"]
    )
    runs["reconciliation_passed"] = runs["return_difference"].abs().le(
        reconciliation_tolerance
    )

    validation_columns = [
        "run_id",
        "algorithm",
        "seed",
        "n_episodes",
        "logged_final_return",
        "mean_total_return",
        "return_difference",
        "reconciliation_passed",
    ]
    if "checkpoint_path" in runs:
        validation_columns.insert(3, "checkpoint_path")
    validation = runs[validation_columns].copy()
    failed = validation.loc[~validation["reconciliation_passed"]]
    if not failed.empty:
        maximum = float(failed["return_difference"].abs().max())
        raise AssertionError(
            "Final-policy reward re-evaluation did not reproduce the logged "
            f"returns; maximum absolute difference was {maximum:.8f}."
        )

    seed_algorithm = (
        runs.groupby(["algorithm", "seed"], as_index=False, observed=True)
        .agg(
            total_return=("mean_total_return", "mean"),
            forward_return=("mean_forward_return", "mean"),
            control_return=("mean_control_return", "mean"),
            absolute_control_penalty=("mean_absolute_control_penalty", "mean"),
            n_configurations=("run_id", "size"),
        )
        .sort_values(["algorithm", "seed"])
        .reset_index(drop=True)
    )

    summary_records = []
    metrics = [
        "total_return",
        "forward_return",
        "control_return",
        "absolute_control_penalty",
    ]
    for algorithm, group in seed_algorithm.groupby("algorithm", observed=True):
        record: dict[str, object] = {
            "algorithm": algorithm,
            "n_seeds": int(group["seed"].nunique()),
        }
        for offset, metric in enumerate(metrics):
            mean, lower, upper = bootstrap_mean_interval(
                group[metric],
                n_bootstrap=n_bootstrap,
                random_seed=500336 + offset,
            )
            record[f"mean_{metric}"] = mean
            record[f"{metric}_ci_lower"] = lower
            record[f"{metric}_ci_upper"] = upper
        summary_records.append(record)
    algorithm_summary = (
        pd.DataFrame(summary_records)
        .sort_values("algorithm")
        .reset_index(drop=True)
    )
    return RewardDecompositionOutputs(
        runs=runs,
        seed_algorithm=seed_algorithm,
        algorithm_summary=algorithm_summary,
        validation=validation,
    )


def save_reward_decomposition_plot(
    algorithm_summary: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Export one compact algorithm-level decomposition figure."""
    with plt.rc_context({
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 400,
    }):
        figure, axis = plt.subplots(figsize=(8, 5.5))
        positions = np.arange(len(algorithm_summary))
        labels = algorithm_summary["algorithm"].str.upper()

        forward_mean = algorithm_summary["mean_forward_return"]
        forward_yerr = np.vstack([
            forward_mean - algorithm_summary["forward_return_ci_lower"],
            algorithm_summary["forward_return_ci_upper"] - forward_mean,
        ])
        control_mean = algorithm_summary["mean_control_return"]
        control_yerr = np.vstack([
            control_mean - algorithm_summary["control_return_ci_lower"],
            algorithm_summary["control_return_ci_upper"] - control_mean,
        ])
        total_mean = algorithm_summary["mean_total_return"]
        total_yerr = np.vstack([
            total_mean - algorithm_summary["total_return_ci_lower"],
            algorithm_summary["total_return_ci_upper"] - total_mean,
        ])

        axis.bar(
            positions,
            forward_mean,
            width=0.55,
            color="#0072B2",
            alpha=0.78,
            yerr=forward_yerr,
            capsize=4,
            label="Forward reward",
        )
        axis.bar(
            positions,
            control_mean,
            width=0.55,
            color="#D55E00",
            alpha=0.78,
            yerr=control_yerr,
            capsize=4,
            label="Control penalty",
        )
        axis.errorbar(
            positions,
            total_mean,
            yerr=total_yerr,
            fmt="D",
            markersize=6,
            color="black",
            capsize=4,
            zorder=4,
            label="Net return",
        )
        axis.axhline(0, color="0.4", linewidth=0.8)
        axis.set_xticks(positions, labels)
        axis.set_ylabel("Mean episode reward")
        axis.set_title("Final-policy reward decomposition")
        axis.grid(axis="y", color="0.88", linewidth=0.7)
        axis.legend(frameon=False)
        figure.tight_layout()
        figure.savefig(
            output_dir / "reward_decomposition_final_policies.pdf",
            bbox_inches="tight",
        )
        figure.savefig(
            output_dir / "reward_decomposition_final_policies.png",
            bbox_inches="tight",
            facecolor="white",
        )
        plt.close(figure)


def export_reward_decomposition(
    episodes: pd.DataFrame,
    outputs: RewardDecompositionOutputs,
    output_dir: str | Path,
    overwrite: bool = False,
) -> Path:
    """Write validated tables and the final-policy decomposition figure."""
    destination = Path(output_dir).expanduser()
    targets = [destination / filename for filename in OUTPUT_FILENAMES.values()]
    targets.extend([
        destination / "reward_decomposition_final_policies.pdf",
        destination / "reward_decomposition_final_policies.png",
    ])
    existing = [path for path in targets if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Reward-decomposition outputs already exist; choose a new output "
            "directory or pass --overwrite: "
            f"{[str(path) for path in existing]}"
        )
    destination.mkdir(parents=True, exist_ok=True)

    frames = {
        "episodes": episodes,
        "runs": outputs.runs,
        "seed_algorithm": outputs.seed_algorithm,
        "algorithm_summary": outputs.algorithm_summary,
        "validation": outputs.validation,
    }
    for key, frame in frames.items():
        frame.to_csv(
            destination / OUTPUT_FILENAMES[key],
            index=False,
            encoding="utf-8",
        )
    save_reward_decomposition_plot(outputs.algorithm_summary, destination)
    return destination.resolve()


def run_batch(
    experiments_root: str | Path,
    output_dir: str | Path,
    episodes: int = 5,
    expected_step: int = 100_000,
    expected_runs: int = 160,
    device: torch.device | str = "cpu",
    n_bootstrap: int = 5_000,
    reconciliation_tolerance: float = 1e-3,
    overwrite: bool = False,
) -> RewardDecompositionOutputs:
    """Evaluate every final policy and export validated decomposition tables."""
    manifest = discover_checkpoint_manifest(experiments_root, expected_step)
    if expected_runs > 0 and len(manifest) != expected_runs:
        raise ValueError(
            f"Expected {expected_runs} final checkpoints but found {len(manifest)}."
        )
    print("Final checkpoints by algorithm:")
    print(manifest.groupby("algorithm").size().to_string())

    episode_records = []
    for position, row in enumerate(manifest.itertuples(index=False), start=1):
        records = evaluate_checkpoint_reward_components(
            row.checkpoint_path,
            episodes=episodes,
            seed=int(row.seed),
            expected_step=expected_step,
            device=device,
        )
        for record in records:
            episode_records.append({
                **{column: getattr(row, column) for column in METADATA_COLUMNS},
                "checkpoint_path": row.checkpoint_path,
                **record,
            })
        if position % 20 == 0 or position == len(manifest):
            print(f"Evaluated reward components for {position}/{len(manifest)} runs.")

    episodes_frame = pd.DataFrame(episode_records)
    outputs = summarise_reward_decomposition(
        episodes_frame,
        n_bootstrap=n_bootstrap,
        reconciliation_tolerance=reconciliation_tolerance,
    )
    destination = export_reward_decomposition(
        episodes_frame,
        outputs,
        output_dir,
        overwrite=overwrite,
    )
    maximum_difference = float(outputs.runs["return_difference"].abs().max())
    print(
        "Maximum absolute difference between decomposed re-evaluation and "
        f"logged final return: {maximum_difference:.8f}"
    )
    print(f"Exported reward-decomposition outputs to {destination}")
    return outputs


def main() -> int:
    """Parse paths and run the complete local batch evaluation."""
    parser = argparse.ArgumentParser(
        description=(
            "Re-evaluate final SAC/TD3 policies and export reward components."
        )
    )
    parser.add_argument("--experiments-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--expected-step", type=int, default=100_000)
    parser.add_argument("--expected-runs", type=int, default=160)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bootstrap-samples", type=int, default=5_000)
    parser.add_argument("--reconciliation-tolerance", type=float, default=1e-3)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    run_batch(
        experiments_root=args.experiments_root,
        output_dir=args.output_dir,
        episodes=args.episodes,
        expected_step=args.expected_step,
        expected_runs=args.expected_runs,
        device=args.device,
        n_bootstrap=args.bootstrap_samples,
        reconciliation_tolerance=args.reconciliation_tolerance,
        overwrite=args.overwrite,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

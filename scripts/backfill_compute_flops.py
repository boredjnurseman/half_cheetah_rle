"""Back-fill the `compute/cumulative_flops` metric into already-completed runs.

`training_flops` is a pure function of algorithm, architecture, and
environment step -- it needs no training-loop instrumentation to compute
after the fact. Runs that finished before `compute_cost.py` existed (or
before it was wired into a given training script) are missing this metric
from their `training.csv`, but don't need to be retrained: this appends
one `compute` row per existing `evaluation` row, computed directly from
each run's own config, and does nothing to any run that already has the
metric (safe to re-run against a mix of old and already-backfilled runs).
"""

import argparse
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.compute_cost import training_flops
from src.utils.training_config import TrainingConfig, load_training_config

# {algorithm tag prefix found in run_id: (algorithm passed to training_flops,
#  config yaml to read hyperparameters from)}. Extend this mapping, not the
# function below, when a new arm needs backfilling.
_ALGORITHM_CONFIGS: dict[str, tuple[str, str]] = {
    "sac_": ("sac", "configs/sac_half_cheetah.yaml"),
    "sb3-sac_": ("sac", "configs/sac_half_cheetah.yaml"),
    "td3_": ("td3", "configs/td3_half_cheetah.yaml"),
    "sb3-td3_": ("td3", "configs/td3_half_cheetah.yaml"),
}


def _match_algorithm(run_name: str) -> tuple[str, str] | None:
    """Return (training_flops algorithm, config path) for a run directory name."""
    for prefix, mapping in _ALGORITHM_CONFIGS.items():
        if run_name.startswith(prefix):
            return mapping
    return None


def _default_roots() -> list[str]:
    """Derive scan roots from each arm's own config, not a hardcoded guess.

    Different algorithms' configs are not guaranteed to share an artifact
    root -- `configs/td3_half_cheetah.yaml` writes to
    `outputs/experiments/td3/half-cheetah`, not
    `outputs/experiments/half-cheetah` alongside SAC's. A fixed default
    list would silently miss an entire algorithm's runs the moment that's
    true, exactly as it did here. Reading each root from `_ALGORITHM_CONFIGS`'
    own config files means this stays correct if a root ever changes again.
    """
    roots: set[Path] = set()
    for prefix, (_, config_path) in _ALGORITHM_CONFIGS.items():
        config = load_training_config(config_path)
        if prefix.startswith("sb3-"):
            roots.add(config.artifact_root.parent / f"{config.artifact_root.name}-sb3")
        else:
            roots.add(config.artifact_root)
    return sorted(str(root) for root in roots)


def _space_dims(config: TrainingConfig) -> tuple[int, int]:
    """Return (obs_dim, action_dim) for `config.env_id`, without touching MuJoCo rendering."""
    import gymnasium as gym
    import numpy as np

    env = gym.make(config.env_id, **config.env_kwargs)
    try:
        obs_dim = int(np.prod(env.observation_space.shape))
        action_dim = int(np.prod(env.action_space.shape))
    finally:
        env.close()
    return obs_dim, action_dim


def backfill_run(run_dir: Path, algorithm: str, config: TrainingConfig) -> int:
    """Append missing compute rows to one run; return how many were written."""
    csv_path = run_dir / "metrics" / "training.csv"
    if not csv_path.is_file():
        return 0

    with csv_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    existing_compute_steps = {
        int(row["step"]) for row in rows if row["category"] == "compute"
    }
    evaluation_steps = sorted(
        {int(row["step"]) for row in rows if row["category"] == "evaluation"}
    )
    missing_steps = [s for s in evaluation_steps if s not in existing_compute_steps]
    if not missing_steps:
        return 0

    obs_dim, action_dim = _space_dims(config)
    new_rows = [
        {
            "step": step,
            "category": "compute",
            "metric": "cumulative_flops",
            "value": training_flops(
                algorithm,
                obs_dim,
                action_dim,
                config.hidden_dims,
                config.batch_size,
                config.warmup_steps,
                step,
                policy_delay=getattr(config, "policy_delay", None) or 1,
            ),
        }
        for step in missing_steps
    ]

    with csv_path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["step", "category", "metric", "value"])
        writer.writerows(new_rows)

    return len(new_rows)


def main() -> int:
    """Parse command-line options and backfill missing compute-cost metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--roots",
        nargs="+",
        default=None,
        help="Experiment roots to scan (default: derived from each arm's own config).",
    )
    args = parser.parse_args()
    roots = args.roots if args.roots is not None else _default_roots()

    config_cache: dict[str, TrainingConfig] = {}
    total_runs_touched = 0
    total_rows_written = 0

    for root in map(Path, roots):
        if not root.is_dir():
            continue
        for run_dir in sorted(root.iterdir()):
            if not run_dir.is_dir():
                continue
            match = _match_algorithm(run_dir.name)
            if match is None:
                continue
            algorithm, config_path = match

            if config_path not in config_cache:
                config_cache[config_path] = load_training_config(config_path)
            config = config_cache[config_path]

            written = backfill_run(run_dir, algorithm, config)
            if written:
                total_runs_touched += 1
                total_rows_written += written
                print(f"{run_dir.name}: wrote {written} compute row(s)")

    print(
        f"\nBack-filled {total_rows_written} row(s) across {total_runs_touched} run(s)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

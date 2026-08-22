"""Train Stable-Baselines3 TD3 on the same config as our own TD3, for comparison."""

import argparse
import dataclasses
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import gymnasium as gym
import numpy as np
from stable_baselines3 import TD3
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

from baselines.sb3.td3_config import sb3_kwargs
from src.envs.factory import make_env
from src.utils.checkpoints import milestone_checkpoint_path, should_replace_best
from src.utils.compute_cost import training_flops
from src.utils.log_metrics import MetricsWriter, run_already_completed
from src.utils.run_lock import RunAlreadyInProgress, run_lock
from src.utils.training_config import (
    TrainingConfig,
    load_training_config,
    run_subdirectory_name,
)


def _space_dim(space: gym.spaces.Space) -> int:
    """Return the flattened dimension of a continuous Box space."""
    if not isinstance(space, gym.spaces.Box):
        raise TypeError(f"Unsupported space type: {type(space).__name__}")
    return int(np.prod(space.shape))


class EvalLoggingCallback(BaseCallback):
    """Periodically evaluate, log metrics, and save best/milestone checkpoints.

    Milestone checks only run at eval_freq boundaries rather than on every
    single environment step (which would mean a second, separate
    evaluate_policy() call per step). This assumes every milestone step is
    itself a multiple of eval_freq — true for the shipped configs
    (e.g. milestones every 20k with eval every 5k) — so if a future config
    breaks that assumption, milestones landing between eval points would
    be silently skipped.
    """

    def __init__(
        self,
        eval_env,
        writer: MetricsWriter,
        eval_freq: int,
        n_eval_episodes: int,
        milestone_steps: frozenset[int],
        milestone_dir: Path,
        best_checkpoint_path: Path,
        best_mean_return: float,
        obs_dim: int,
        action_dim: int,
        hidden_dims: tuple[int, ...],
        batch_size: int,
        warmup_steps: int,
        policy_delay: int,
    ) -> None:
        super().__init__()
        self.eval_env = eval_env
        self.writer = writer
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.milestone_steps = milestone_steps
        self.milestone_dir = milestone_dir
        self.best_checkpoint_path = best_checkpoint_path
        # Seeded with the step-0 result so the first in-loop comparison is
        # against the untrained policy's return, not -inf.
        self.best_mean_return = best_mean_return
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_dims = hidden_dims
        self.batch_size = batch_size
        self.warmup_steps = warmup_steps
        self.policy_delay = policy_delay

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq != 0:
            return True

        mean_return, std_return = evaluate_policy(
            self.model,
            self.eval_env,
            n_eval_episodes=self.n_eval_episodes,
            deterministic=True,
        )
        self.writer.log(
            "evaluation",
            self.num_timesteps,
            {"mean_return": mean_return, "std_return": std_return},
        )
        # SB3's own train_freq=1/gradient_steps=1 (see td3_config.py) matches
        # our own ~1-gradient-step-per-env-step convention, and SB3's TD3
        # uses the same policy_delay semantics, so the same analytical
        # FLOPs formula applies unchanged to this baseline.
        self.writer.log(
            "compute",
            self.num_timesteps,
            {
                "cumulative_flops": training_flops(
                    "td3",
                    self.obs_dim,
                    self.action_dim,
                    self.hidden_dims,
                    self.batch_size,
                    self.warmup_steps,
                    self.num_timesteps,
                    policy_delay=self.policy_delay,
                ),
            },
        )

        if self.num_timesteps in self.milestone_steps:
            # SB3's native format is a .zip, not our checkpoints.py .pt —
            # reuse the shared step-numbering helper, just swap the suffix.
            path = milestone_checkpoint_path(
                self.milestone_dir, self.num_timesteps
            ).with_suffix(".zip")
            self.model.save(path)

        if should_replace_best(mean_return, self.best_mean_return):
            self.model.save(self.best_checkpoint_path)
            self.best_mean_return = mean_return

        return True


def _sb3_artifact_root(config: TrainingConfig) -> Path:
    """Return a sibling of the TD3 artifact root, so runs never collide."""
    return config.artifact_root.parent / f"{config.artifact_root.name}-sb3"


def _sb3_run_dir(config: TrainingConfig) -> Path:
    """Return this run's directory under the SB3 artifact root."""
    return _sb3_artifact_root(config) / run_subdirectory_name(config)


def train(config: TrainingConfig) -> None:
    """Run one SB3 TD3 baseline matched to `config`."""
    train_env = Monitor(make_env(config.env_id, config.seed, **config.env_kwargs))
    eval_env = Monitor(make_env(config.env_id, config.seed, **config.env_kwargs))

    try:
        obs_dim = _space_dim(train_env.observation_space)
        action_dim = _space_dim(train_env.action_space)
        model = TD3("MlpPolicy", train_env, **sb3_kwargs(config, action_dim))

        run_dir = _sb3_run_dir(config)
        csv_path = run_dir / "metrics" / "training.csv"
        tensorboard_dir = run_dir / "tensorboard"
        milestone_dir = run_dir / "checkpoints" / "milestones"
        best_checkpoint_path = run_dir / "checkpoints" / "best.zip"
        milestone_dir.mkdir(parents=True, exist_ok=True)
        best_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        with MetricsWriter(
            csv_path, tensorboard_dir, clear_existing_tensorboard=True
        ) as writer:
            # Step-0 evaluation of the untrained policy, matching our own
            # TD3 pipeline's initial checkpoint/evaluation before training.
            # This also seeds the "best so far" checkpoint and doubles as
            # the first milestone (step 0), exactly like scripts/td3_train.py.
            mean_return, std_return = evaluate_policy(
                model,
                eval_env,
                n_eval_episodes=config.evaluation_episodes,
                deterministic=True,
            )
            writer.log(
                "evaluation",
                0,
                {"mean_return": mean_return, "std_return": std_return},
            )
            writer.log("compute", 0, {"cumulative_flops": 0})
            model.save(milestone_checkpoint_path(milestone_dir, 0).with_suffix(".zip"))
            model.save(best_checkpoint_path)

            callback = EvalLoggingCallback(
                eval_env,
                writer,
                eval_freq=config.evaluation_interval,
                n_eval_episodes=config.evaluation_episodes,
                milestone_steps=frozenset(config.milestone_steps),
                milestone_dir=milestone_dir,
                best_checkpoint_path=best_checkpoint_path,
                best_mean_return=mean_return,
                obs_dim=obs_dim,
                action_dim=action_dim,
                hidden_dims=config.hidden_dims,
                batch_size=config.batch_size,
                warmup_steps=config.warmup_steps,
                policy_delay=config.policy_delay,
            )
            model.learn(total_timesteps=config.total_steps, callback=callback)
    finally:
        train_env.close()
        eval_env.close()


def main() -> None:
    """Parse command-line options and train the SB3 TD3 baseline."""
    parser = argparse.ArgumentParser(description="Train SB3 TD3 baseline")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override the config's seed, e.g. for a multi-seed sweep.",
    )
    parser.add_argument(
        "--activation",
        default=None,
        help="Override the config's activation (relu, silu, hardtanh, tanh).",
    )
    args = parser.parse_args()

    config = load_training_config(args.config)
    overrides: dict[str, object] = {"algorithm": "sb3-td3"}
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.activation is not None:
        overrides["activation"] = args.activation
    config = dataclasses.replace(config, **overrides)

    csv_path = _sb3_run_dir(config) / "metrics" / "training.csv"
    if run_already_completed(csv_path, config.total_steps):
        print(f"skip: {_sb3_run_dir(config)} already completed")
        return

    try:
        with run_lock(_sb3_run_dir(config)):
            train(config)
    except RunAlreadyInProgress as error:
        print(f"skip: {error}")
        return


if __name__ == "__main__":
    main()

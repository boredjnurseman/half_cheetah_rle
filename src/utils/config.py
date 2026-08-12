"""Load and validate YAML configuration for SAC training workflows."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class TrainingConfig:
    """Immutable, flattened configuration consumed by training scripts."""

    env_id: str
    seed: int
    env_kwargs: dict[str, Any]
    cuda: bool
    hidden_dims: list[int]
    activation: str
    actor_lr: float
    critic_lr: float
    alpha_lr: float
    gamma: float
    tau: float
    initial_alpha: float
    replay_capacity: int
    batch_size: int
    warmup_steps: int
    total_steps: int
    update_every: int
    log_interval: int
    evaluation_interval: int
    evaluation_episodes: int
    checkpoint_path: Path
    csv_path: Path
    tensorboard_dir: Path


def load_training_config(path: str | Path) -> TrainingConfig:
    """Load a complete training configuration and reject unsafe values."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Configuration not found: {source}")

    raw = yaml.safe_load(source.read_text())
    if not isinstance(raw, dict):
        raise TypeError("configuration root must be a mapping")

    try:
        model = raw["model"]
        optimiser = raw["optimiser"]
        sac = raw["sac"]
        training = raw["training"]
        artifacts = raw["artifacts"]
        config = TrainingConfig(
            env_id=str(raw["env_id"]),
            seed=int(raw["seed"]),
            env_kwargs=dict(raw["env_kwargs"]),
            cuda=bool(raw["cuda"]),
            hidden_dims=[int(width) for width in model["hidden_dims"]],
            activation=str(model["activation"]),
            actor_lr=float(optimiser["actor_lr"]),
            critic_lr=float(optimiser["critic_lr"]),
            alpha_lr=float(optimiser["alpha_lr"]),
            gamma=float(sac["gamma"]),
            tau=float(sac["tau"]),
            initial_alpha=float(sac["initial_alpha"]),
            replay_capacity=int(training["replay_capacity"]),
            batch_size=int(training["batch_size"]),
            warmup_steps=int(training["warmup_steps"]),
            total_steps=int(training["total_steps"]),
            update_every=int(training["update_every"]),
            log_interval=int(training["log_interval"]),
            evaluation_interval=int(training["evaluation_interval"]),
            evaluation_episodes=int(training["evaluation_episodes"]),
            checkpoint_path=Path(artifacts["checkpoint_path"]),
            csv_path=Path(artifacts["csv_path"]),
            tensorboard_dir=Path(artifacts["tensorboard_dir"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid training configuration: {error}") from error

    _validate_training_config(config)
    return config


def _validate_training_config(config: TrainingConfig) -> None:
    """Enforce cross-field constraints after parsing primitive values."""
    if not config.env_id:
        raise ValueError("env_id must not be empty")
    if not config.hidden_dims or any(width <= 0 for width in config.hidden_dims):
        raise ValueError("hidden_dims must be positive")
    if any(rate <= 0 for rate in (config.actor_lr, config.critic_lr, config.alpha_lr)):
        raise ValueError("learning rates must be positive")
    if not 0.0 <= config.gamma <= 1.0:
        raise ValueError("gamma must be between 0 and 1")
    if not 0.0 <= config.tau <= 1.0:
        raise ValueError("tau must be between 0 and 1")
    if config.initial_alpha <= 0.0:
        raise ValueError("initial_alpha must be positive")

    positive_counts = (
        config.replay_capacity,
        config.batch_size,
        config.total_steps,
        config.update_every,
        config.log_interval,
        config.evaluation_interval,
        config.evaluation_episodes,
    )
    if any(value <= 0 for value in positive_counts):
        raise ValueError("training counts must be positive")
    if config.warmup_steps < 0:
        raise ValueError("warmup_steps must be non-negative")
    if config.batch_size > config.replay_capacity:
        raise ValueError("batch_size must not exceed replay_capacity")

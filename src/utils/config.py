"""Load and validate YAML configuration for experiment workflows."""

from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class TrainingConfig:
    """Validated experiment settings consumed by agent entry points."""

    env_id: str
    seed: int
    env_kwargs: dict[str, Any]
    cuda: bool
    hidden_dims: tuple[int, ...]
    activation: str
    actor_lr: float
    critic_lr: float
    alpha_lr: float
    gamma: float
    tau: float
    replay_capacity: int
    replay_sampling: str
    batch_size: int
    warmup_steps: int
    total_steps: int
    update_every: int
    log_interval: int
    evaluation_interval: int
    evaluation_episodes: int
    milestone_steps: tuple[int, ...]
    artifact_root: Path
    # Not a YAML field — the entry-point script stamps this in via
    # dataclasses.replace() right after loading, since it's inherent to
    # which script is running, not something a config file should choose.
    algorithm: str = "sac"
    # sac specific
    initial_alpha: float = None
    # ddpg/td3 specific
    noise_seed: int = None
    act_noise: float = None
    target_noise: float = None
    noise_clip: float = None
    policy_delay: int = None
    critic_loss: str = None
    
    @property
    def run_dir(self) -> Path:
        """Return the run directory naming replay mode, activation, and seed."""
        return self.artifact_root / run_subdirectory_name(self)

    @property
    def best_checkpoint_path(self) -> Path:
        """Return the selected-policy checkpoint path for this seed."""
        return self.run_dir / "checkpoints" / "best.pt"

    @property
    def milestone_checkpoint_dir(self) -> Path:
        """Return the policy-milestone directory for this seed."""
        return self.run_dir / "checkpoints" / "milestones"

    @property
    def csv_path(self) -> Path:
        """Return the long-form metric path for this seed."""
        return self.run_dir / "metrics" / "training.csv"

    @property
    def tensorboard_dir(self) -> Path:
        """Return the TensorBoard log directory for this seed."""
        return self.run_dir / "tensorboard"


def run_subdirectory_name(config: TrainingConfig) -> str:
    """Return the per-run directory name: algorithm, replay mode, activation, seed.

    Distinct algorithms (SAC, DDPG, TD3, the SB3 baseline), distinct arms of a
    hyperparameter grid (activation, replay strategy), and distinct seeds
    must never share a run directory, or one run's checkpoints/metrics
    would silently overwrite another's — as happened with the plain
    `seed-{seed}` naming this replaces, and would happen again for two
    algorithms sharing a HalfCheetah artifact root without this prefix.
    """
    return f"{config.algorithm}_{config.replay_sampling}_{config.activation}_{config.seed}"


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
        training = raw["training"]
        evaluation = raw["evaluation"]
        artifacts = raw["artifacts"]
        
        # could have sac, ddpg or other configs
        sac = raw.get("sac")
        ddpg = raw.get("ddpg")
        td3 = raw.get("td3")
        
        if sac is not None:
            config = TrainingConfig(
                algorithm="sac",
                env_id=str(raw["env_id"]),
                seed=int(raw["seed"]),
                env_kwargs=dict(raw["env_kwargs"]),
                cuda=bool(raw["cuda"]),
                hidden_dims=tuple(int(width) for width in model["hidden_dims"]),
                activation=str(model["activation"]),
                actor_lr=float(optimiser["actor_lr"]),
                critic_lr=float(optimiser["critic_lr"]),
                alpha_lr=float(optimiser["alpha_lr"]),
                gamma=float(sac["gamma"]),
                tau=float(sac["tau"]),
                initial_alpha=float(sac["initial_alpha"]),
                replay_capacity=int(training["replay_capacity"]),
                replay_sampling=str(training["replay_sampling"]),
                batch_size=int(training["batch_size"]),
                warmup_steps=int(training["warmup_steps"]),
                total_steps=int(training["total_steps"]),
                update_every=int(training["update_every"]),
                log_interval=int(training["log_interval"]),
                evaluation_interval=int(evaluation["interval"]),
                evaluation_episodes=int(evaluation["episodes"]),
                milestone_steps=tuple(int(step) for step in training["milestone_steps"]),
                artifact_root=Path(artifacts["root"]),
            )
        elif ddpg is not None:
            config = TrainingConfig(
                algorithm="ddpg",
                env_id=str(raw["env_id"]),
                seed=int(raw["seed"]),
                env_kwargs=dict(raw["env_kwargs"]),
                cuda=bool(raw["cuda"]),
                hidden_dims=tuple(int(width) for width in model["hidden_dims"]),
                activation=str(model["activation"]),
                actor_lr=float(optimiser["actor_lr"]),
                critic_lr=float(optimiser["critic_lr"]),
                alpha_lr=float(optimiser["alpha_lr"]),
                gamma=float(ddpg["gamma"]),
                tau=float(ddpg["tau"]),
                noise_seed=int(ddpg["noise_seed"]),
                act_noise=float(ddpg["act_noise"]),
                critic_loss=str(ddpg["critic_loss"]),
                replay_capacity=int(training["replay_capacity"]),
                replay_sampling=str(training["replay_sampling"]),
                batch_size=int(training["batch_size"]),
                warmup_steps=int(training["warmup_steps"]),
                total_steps=int(training["total_steps"]),
                update_every=int(training["update_every"]),
                log_interval=int(training["log_interval"]),
                evaluation_interval=int(evaluation["interval"]),
                evaluation_episodes=int(evaluation["episodes"]),
                milestone_steps=tuple(int(step) for step in training["milestone_steps"]),
                artifact_root=Path(artifacts["root"]),
            )
        elif td3 is not None:
            config = TrainingConfig(
                algorithm="td3",
                env_id=str(raw["env_id"]),
                seed=int(raw["seed"]),
                env_kwargs=dict(raw["env_kwargs"]),
                cuda=bool(raw["cuda"]),
                hidden_dims=tuple(int(width) for width in model["hidden_dims"]),
                activation=str(model["activation"]),
                actor_lr=float(optimiser["actor_lr"]),
                critic_lr=float(optimiser["critic_lr"]),
                alpha_lr=float(optimiser["alpha_lr"]),
                gamma=float(td3["gamma"]),
                tau=float(td3["tau"]),
                noise_seed=int(td3["noise_seed"]),
                act_noise=float(td3["act_noise"]),
                target_noise=float(td3["target_noise"]),
                noise_clip=float(td3["noise_clip"]),
                policy_delay=int(td3["policy_delay"]),
                critic_loss=str(td3["critic_loss"]),
                replay_capacity=int(training["replay_capacity"]),
                replay_sampling=str(training["replay_sampling"]),
                batch_size=int(training["batch_size"]),
                warmup_steps=int(training["warmup_steps"]),
                total_steps=int(training["total_steps"]),
                update_every=int(training["update_every"]),
                log_interval=int(training["log_interval"]),
                evaluation_interval=int(evaluation["interval"]),
                evaluation_episodes=int(evaluation["episodes"]),
                milestone_steps=tuple(int(step) for step in training["milestone_steps"]),
                artifact_root=Path(artifacts["root"]),
            )
        else:
            raise ValueError("unsupported agent implementation")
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
    
    if config.algorithm == "sac" and (config.initial_alpha is None or config.initial_alpha <= 0.0):
        raise ValueError("initial_alpha must be set and positive")
    if config.algorithm in ["ddpg", "td3"] and config.noise_seed is None:
        raise ValueError("noise_seed must be set")
    if config.algorithm in ["ddpg", "td3"] and (config.act_noise is None or config.act_noise < 0.0):
        raise ValueError("act_noise must be set and not negative")
    if config.algorithm in ["ddpg", "td3"] and config.critic_loss is None:
        raise ValueError("critic_loss must be set")
    if config.algorithm == "td3" and (config.target_noise is None or config.target_noise < 0.0):
        raise ValueError("target_noise must be set and not negative")
    if config.algorithm == "td3" and (config.noise_clip is None or config.noise_clip < 0.0):
        raise ValueError("noise_clip must be set and not negative")
    if config.algorithm == "td3" and (config.policy_delay is None or config.policy_delay < 0):
        raise ValueError("policy_delay must be set and not negative")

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
        raise ValueError("training and evaluation counts must be positive")
    if config.warmup_steps < 0:
        raise ValueError("warmup_steps must be non-negative")
    if config.batch_size > config.replay_capacity:
        raise ValueError("batch_size must not exceed replay_capacity")
    if config.replay_sampling not in ("uniform", "prioritised"):
        raise ValueError("replay_sampling must be 'uniform' or 'prioritised'")

    milestones = config.milestone_steps
    if (
        not milestones
        or milestones[0] != 0
        or any(left >= right for left, right in pairwise(milestones))
        or milestones[-1] > config.total_steps
    ):
        raise ValueError(
            "milestone_steps must begin at zero, increase uniquely, and not "
            "exceed total_steps"
        )

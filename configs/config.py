from dataclasses import dataclass
from typing import Any
from pathlib import Path

@dataclass(frozen=True)
class TrainingConfig:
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
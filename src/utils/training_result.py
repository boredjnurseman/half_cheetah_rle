"""Captures common training functions and types."""

from dataclasses import dataclass
from pathlib import Path

import torch

from .training_config import TrainingConfig


@dataclass(frozen=True)
class TrainingResult:
    """Selected best policy and milestone outputs from one training run."""

    best_mean_return: float
    best_step: int
    best_checkpoint_path: Path
    milestone_checkpoint_paths: tuple[Path, ...]

def choose_device(cuda: bool) -> torch.device:
    """Select CUDA only when both requested and available."""
    return torch.device("cuda" if cuda and torch.cuda.is_available() else "cpu")

def evaluation_due(step: int, config: TrainingConfig) -> bool:
    """Return whether interval, milestone, or final evaluation is due."""
    if step < 0:
        raise ValueError("step must be non-negative")
    return (
        step in config.milestone_steps
        or step % config.evaluation_interval == 0
        or step == config.total_steps
    )
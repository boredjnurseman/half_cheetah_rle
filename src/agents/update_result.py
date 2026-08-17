"""Captures the results of agent updates."""

from dataclasses import dataclass

import torch


@dataclass
class UpdateResult:
    """Common scalar diagnostics returned after one gradient update."""
    critic_loss: float
    actor_loss: float
    priority_errors: torch.Tensor

@dataclass
class SACUpdateResult(UpdateResult):
    """SAC based diagnostics."""
    q1_loss: float
    q2_loss: float
    temperature_loss: float
    alpha: float

@dataclass
class DDPGUpdateResult(UpdateResult):
    """DDPG based diagnostics."""

@dataclass
class CriticUpdateResult:
    """Common scalar diagnostics returned after one critic gradient update."""
    q1_loss: float
    q2_loss: float
    priority_errors: torch.Tensor

@dataclass
class ActorUpdateResult:
    """Common scalar diagnostics returned after one actor gradient update."""
    actor_loss: float
    
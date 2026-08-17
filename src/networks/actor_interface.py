"""Abstract contracts for contineous actor implementations."""

from abc import ABC, abstractmethod

import torch


class IActor(ABC):
    """Interface for an actor network."""

class IDetermActor(IActor):
    """Interface for a deterministic actor."""
    
    @abstractmethod
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Return mu_w(s) the chosen policy action."""

class ISoftActor(IActor):
    
    @abstractmethod
    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return μ_w(s), log σ_w(s): the policy's Gaussian parameters."""
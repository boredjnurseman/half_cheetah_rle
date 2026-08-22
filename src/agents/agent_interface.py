"""Abstract contracts for continuous agents."""

from abc import ABC, abstractmethod

import numpy as np
import torch
from numpy.typing import ArrayLike

from ..utils.batch import Batch
from .update_result import ActorUpdateResult, CriticUpdateResult, UpdateResult


class IAgent(ABC):
    """Interface for an agent."""
    
    @abstractmethod
    def update(self, batch: Batch, weight: torch.Tensor) -> UpdateResult:
        """Perform one update on agent networks."""
        
class IDetermAgent(IAgent):
    """Interface for a deterministic agent."""
    
    @abstractmethod
    def select_action(self, obs: ArrayLike) -> np.ndarray:
        """Return a = Actor_w(s) ~ max_a q(s, a)"""

class ISoftAgent(IAgent):
    """Interface for a soft stochastic agent."""
    
    @abstractmethod
    def select_action(self, obs: ArrayLike, deterministic: bool = False) -> np.ndarray:
        """Return a = Actor_w^env(s, Ξ), Ξ ~ N(0,I) (Ξ=0 when deterministic)"""

class IDelayedAgent(ABC):
    """Interface for a delayed agent e.g. TD3"""

    @abstractmethod
    def update_critic(self, batch: Batch, weight: torch.Tensor) -> CriticUpdateResult:
        """Perform one update on the critic network/s only."""
    
    @abstractmethod
    def update_actor(self, batch: Batch) -> ActorUpdateResult:
        """Perform one update on the actor network only."""

class IDDAgent(IDelayedAgent, IDetermAgent):
    """Interface for a delayed deterministic agent."""
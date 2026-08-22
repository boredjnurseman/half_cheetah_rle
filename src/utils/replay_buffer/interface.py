"""Abstract contracts for uniform and priority-based replay buffers."""

from abc import ABC, abstractmethod


class IReplayBuffer(ABC):
    """Interface for a replay buffer."""

    @abstractmethod
    def add_sample(self, obs, action, reward, next_obs, terminated):
        """Store one environment transition."""

    @abstractmethod
    def select_batch(self, batch_size):
        """Select a transition batch for a learner update."""


class IPriorityReplayBuffer(IReplayBuffer, ABC):
    """Interface for a replay buffer with prioritised experience replay."""

    @abstractmethod
    def add_sample(self, obs, action, reward, next_obs, terminated, error):
        """Store one transition with its current TD error."""

    @abstractmethod
    def update_priorities(self, indices, errors):
        """Overwrite stored priorities for previously sampled transitions."""

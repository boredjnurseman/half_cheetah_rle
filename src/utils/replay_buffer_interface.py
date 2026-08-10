from abc import ABC, abstractmethod

class IReplayBuffer(ABC):
    """Interface for a replay buffer."""
    
    @abstractmethod
    def store_transition(self, state, action, reward, next_state, is_terminal, time_step=None) -> int:
        """Store agent experience capturing state, action, reward, next state, terminal."""
    
    @abstractmethod
    def sample_batch(self, batch_size):
        """"Return a sample batch from the replay buffer."""

class IPriorityReplayBuffer(IReplayBuffer, ABC):
    """Interface for a replay buffer with priority queue implementation."""
    
    @abstractmethod
    def store_transition(self, state, action, reward, next_state, is_terminal, error, time_step=None):
        """Store agent experience by error such that high error elements are selected first from the buffer."""
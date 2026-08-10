from abc import ABC, abstractmethod

class IReplayBuffer(ABC):
    """Interface for a replay buffer."""
    
    @abstractmethod
    def add_sample(self, obs, action, reward, next_obs, terminated, time_step=None):
        pass
    
    @abstractmethod
    def select_batch(self, batch_size):
        pass

class IPriorityReplayBuffer(IReplayBuffer, ABC):
    """Interface for a replay buffer with prioritized experience replay."""
    
    @abstractmethod
    def add_sample(self, obs, action, reward, next_obs, terminated, error, time_step=None):
        pass
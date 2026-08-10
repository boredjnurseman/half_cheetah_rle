"""Prioritized replay-buffer implementation location."""

import numpy as np
from replay_buffer import ReplayBuffer
from replay_buffer_interface import IPriorityReplayBuffer

class PrioritizedReplayBuffer(ReplayBuffer, IPriorityReplayBuffer):
    def __init__(self, max_size, input_dim, action_dim, epsilon=1e-6):
        super().__init__(max_size, input_dim, action_dim)
        self.priorities_memory = np.zeros(self.buffer_size)
        self.epsilon = epsilon
    
    def store_transition(self, state, action, reward, next_state, is_terminal, error, time_step=None):
        idx = super().store_transition(state, action, reward, next_state, is_terminal, time_step)
        self.priorities_memory[idx] = abs(error)
    
    def sample_batch(self, batch_size):
        if self.count == 0:
            raise ValueError("Replay buffer is empty")
        
        max_idx = min(self.count, self.buffer_size)
        priorities = self.priorities_memory[:max_idx]
        priorities = np.maximum(priorities, self.epsilon)
        probabilities = priorities / np.sum(priorities)
        batch_size = min(batch_size, max_idx)
        batch = np.random.choice(max_idx, batch_size, replace=False, p=probabilities)
        
        return self._get_batch(batch), batch
    
    def update_priorities(self, batch, new_errors):
        self.priorities_memory[batch] = np.abs(new_errors)
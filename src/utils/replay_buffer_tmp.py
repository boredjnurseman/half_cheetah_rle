"""Replay-buffer implementation location."""
import numpy as np
from replay_buffer_interface import IReplayBuffer

class ReplayBuffer(IReplayBuffer):
    def __init__(self, max_size, input_dim, action_dim):
        self.buffer_size = max_size
        self.count = 0
        self.state_memory = np.zeros((self.buffer_size, input_dim))
        self.action_memory = np.zeros((self.buffer_size, action_dim))
        self.reward_memory = np.zeros(self.buffer_size)
        self.next_state_memory = np.zeros((self.buffer_size, input_dim))
        self.terminal_memory = np.zeros(self.buffer_size)
        self.time_step_memory = np.zeros(self.buffer_size)
        
    def store_transition(self, state, action, reward, next_state, is_terminal, time_step=None) -> int:
        idx = self.count % self.buffer_size
        
        self.state_memory[idx] = state
        self.action_memory[idx] = action
        self.reward_memory[idx] = reward
        self.next_state_memory[idx] = next_state
        self.terminal_memory[idx] = is_terminal
        self.time_step_memory[idx] = time_step
        
        self.count += 1
        
        return idx
    
    def sample_batch(self, batch_size):
        if self.count == 0:
            raise ValueError("Replay buffer is empty")
        
        max_idx = min(self.count, self.buffer_size)
        batch_size = min(batch_size, max_idx)
        batch = np.random.choice(max_idx, batch_size, replace=False)
        
        return self._get_batch(batch)
    
    def _get_batch(self, batch):
        states = self.state_memory[batch]
        actions = self.action_memory[batch]
        rewards = self.reward_memory[batch]
        next_states = self.next_state_memory[batch]
        terminals = self.terminal_memory[batch]
        time_steps = self.time_step_memory[batch]
        
        return states, actions, rewards, next_states, terminals, time_steps
        
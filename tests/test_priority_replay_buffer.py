"""Tests for prioritized replay-buffer behaviour."""

import numpy as np
import pytest
import torch

from src.utils.prioritised_replay_buffer import PrioritisedReplayBuffer


class DummyEnv:
    observation_space = type("Obs", (), {"shape": (2,)})
    action_space = type("Actions", (), {"shape": (1,)})
    
@pytest.fixture
def buffer():
    env = DummyEnv()
    return PrioritisedReplayBuffer(env, capacity=10)

# input validation
def test_prioritized_buffer_with_invalid_alpha_fails():
    env = DummyEnv()
    
    with pytest.raises(ValueError):
        PrioritisedReplayBuffer(env, capacity=10, alpha=2)

def test_prioritized_buffer_with_invalid_beta_fails():
    env = DummyEnv()
    
    with pytest.raises(ValueError):
        PrioritisedReplayBuffer(env, capacity=10, beta=-2)
        
def test_prioritized_buffer_with_invalid_priority_floor_fails():
    env = DummyEnv()
    
    with pytest.raises(ValueError):
        PrioritisedReplayBuffer(env, capacity=10, priority_floor=-1)

# happy path
def test_prioritized_buffer_initialisation(buffer):
    assert len(buffer) == 0

def test_prioritized_buffer_add_and_sample(buffer):
    obs = np.array([1.0, 2.0])
    action = np.array([0.5])
    reward = 3.0
    next_obs = np.array([2.0, 3.0])
    terminated = False
    error = -5.0
    
    buffer.add_sample(obs, action, reward, next_obs, terminated, error)
    assert len(buffer) == 1
    
    sample = buffer.select_batch(batch_size=1)
    
    np.testing.assert_allclose(sample.batch.obs[0].cpu().numpy(), obs)
    np.testing.assert_allclose(sample.batch.action[0].cpu().numpy(), action)
    np.testing.assert_allclose(sample.batch.next_obs[0].cpu().numpy(), next_obs)
    np.testing.assert_allclose(sample.weights.cpu().numpy(), np.array([[1.]]))
    assert sample.batch.reward[0].item() == reward
    assert sample.batch.terminated[0].item() == 0

def test_prioritized_buffer_update_priorities(buffer):
    buffer.add_sample(np.array([1.0, 2.0]), np.array([0.1]), 0.5, np.array([2.0, 3.0]), False, 5.0)
    assert len(buffer) == 1.0
    assert buffer._errors[0] == 5.0
    
    new_errors = torch.as_tensor(np.array([-1.3]), dtype=torch.float32)
    
    buffer.update_priorities(indices=np.array([0]), errors=new_errors)
    assert buffer._errors[0] == 1.3
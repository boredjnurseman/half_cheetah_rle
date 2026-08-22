"""Tests for replay-buffer behaviour."""

import numpy as np
import pytest

from src.utils.replay_buffer.buffer import ReplayBuffer


class DummyEnv:
    observation_space = type("Obs", (), {"shape": (2,)})
    action_space = type("Actions", (), {"shape": (1,)})

@pytest.fixture
def buffer():
    env = DummyEnv()
    return ReplayBuffer(env, capacity=10)

# input validations
def test_buffer_with_negative_capacity_fails():
    """Verify that a negative capacity raises ValueError."""
    env = DummyEnv()

    with pytest.raises(ValueError):
        ReplayBuffer(env, capacity=-1)

# add sample validation
def test_add_sample_invalid_obs_fails(buffer):
    """Verify that a wrongly shaped observation raises ValueError."""
    obs = np.array([1.0, 2.0, 3.0])
    action = np.array([0.5])
    reward = 3.0
    next_obs = np.array([2.0, 3.0])
    terminated = False

    with pytest.raises(ValueError):
        buffer.add_sample(obs, action, reward, next_obs, terminated)

def test_add_sample_invalid_action_fails(buffer):
    """Verify that a wrongly shaped action raises ValueError."""
    obs = np.array([1.0, 2.0])
    action = np.array([0.5, 0.6])
    reward = 3.0
    next_obs = np.array([2.0, 3.0])
    terminated = False

    with pytest.raises(ValueError):
        buffer.add_sample(obs, action, reward, next_obs, terminated)

def test_add_sample_invalid_next_obs_fails(buffer):
    """Verify that a wrongly shaped next observation raises ValueError."""
    obs = np.array([1.0, 2.0])
    action = np.array([0.5])
    reward = 3.0
    next_obs = np.array([2.0, 3.0, 4.0])
    terminated = False

    with pytest.raises(ValueError):
        buffer.add_sample(obs, action, reward, next_obs, terminated)

# select batch validation
def test_select_batch_on_empty_buffer_fails(buffer):
    """Verify that sampling from an empty buffer raises ValueError."""
    with pytest.raises(ValueError):
        buffer.select_batch(batch_size=1)

def test_select_batch_empty_batch_fails(buffer):
    """Verify that requesting a zero-sized batch raises ValueError."""
    buffer.add_sample(np.array([1.0, 2.0]), np.array([0.5]), 3.0, np.array([2.0, 3.0]), False)

    with pytest.raises(ValueError):
        _ = buffer.select_batch(batch_size=0)

# happy path
def test_buffer_initialisation(buffer):
    """Verify that a freshly constructed buffer is empty."""
    assert len(buffer) == 0

def test_buffer_add_and_sample(buffer):
    """Verify that one stored transition round-trips through select_batch unchanged."""
    obs = np.array([1.0, 2.0])
    action = np.array([0.5])
    reward = 3.0
    next_obs = np.array([2.0, 3.0])
    terminated = False
    
    buffer.add_sample(obs, action, reward, next_obs, terminated)
    assert len(buffer) == 1
    
    sample = buffer.select_batch(batch_size=1)
    
    np.testing.assert_allclose(sample.batch.obs[0].cpu().numpy(), obs)
    np.testing.assert_allclose(sample.batch.action[0].cpu().numpy(), action)
    np.testing.assert_allclose(sample.batch.next_obs[0].cpu().numpy(), next_obs)
    assert sample.batch.reward[0].item() == reward
    assert sample.batch.terminated[0].item() == 0

def test_buffer_overwrites_if_full():
    """Verify that a full buffer overwrites its oldest transition first."""
    env = DummyEnv()
    buffer = ReplayBuffer(env, capacity=2)
    action = np.array([0.5])
    reward = 3.0
    
    buffer.add_sample(np.array([1.0, 2.0]), action, reward, np.array([2.0, 3.0]), False)
    buffer.add_sample(np.array([2.0, 3.0]), action, reward, np.array([3.0, 4.0]), False)
    assert len(buffer) == 2
    
    buffer.add_sample(np.array([3.0, 4.0]), action, reward, np.array([4.0, 5.0]), False)
    assert len(buffer) == 2
    
    sample = buffer.select_batch(batch_size=2)
    sample_obs = sample.batch.obs.cpu().numpy()
    assert np.all(sample_obs != np.array([1.0, 2.0]))
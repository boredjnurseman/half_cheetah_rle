"""Tests for shared agent behaviour."""

import numpy as np

from src.agents.ddpg_agent import DDPGAgent
from src.agents.sac_agent import SACAgent
from src.agents.td3_agent import TD3Agent


def test_sac_deterministic_action_is_repeatable():
    """Deterministic inference must return an identical normalised action."""
    agent = SACAgent(obs_dim=3, action_dim=2, hidden_dims=[8])
    obs = np.array([0.1, -0.2, 0.3], dtype=np.float32)

    first = agent.select_action(obs, deterministic=True)
    second = agent.select_action(obs, deterministic=True)

    assert np.array_equal(first, second)

def test_ddpg_deterministic_action_is_repeatable():
    """Deterministic inference must return an identical normalised action."""
    # act_noise = 0 removes any noise
    agent = DDPGAgent(obs_dim=3, action_dim=2, hidden_dims=[8], act_noise=0.0)
    obs = np.array([0.1, -0.2, 0.3], dtype=np.float32)

    first = agent.select_action(obs)
    second = agent.select_action(obs)

    assert np.array_equal(first, second)
    
def test_ddpg_noisy_action_is_not_repeatable():
    """Noisy exploration returns a different normalised action."""
    
    agent = DDPGAgent(obs_dim=3, action_dim=2, hidden_dims=[8])
    obs = np.array([0.1, -0.2, 0.3], dtype=np.float32)

    first = agent.select_action(obs)
    second = agent.select_action(obs)

    assert not np.array_equal(first, second)

def test_td3_deterministic_action_is_repeatable():
    """Deterministic inference must return an identical normalised action."""
    # act_noise = 0 removes any noise
    agent = TD3Agent(obs_dim=3, action_dim=2, hidden_dims=[8], act_noise=0.0)
    obs = np.array([0.1, -0.2, 0.3], dtype=np.float32)

    first = agent.select_action(obs)
    second = agent.select_action(obs)

    assert np.array_equal(first, second)
    
def test_td3_noisy_action_is_not_repeatable():
    """Noisy exploration returns a different normalised action."""
    
    agent = TD3Agent(obs_dim=3, action_dim=2, hidden_dims=[8])
    obs = np.array([0.1, -0.2, 0.3], dtype=np.float32)

    first = agent.select_action(obs)
    second = agent.select_action(obs)

    assert not np.array_equal(first, second)
"""Tests for shared agent behavior."""

import numpy as np

from src.agents.sac_agent import SACAgent


def test_sac_deterministic_action_is_repeatable():
    agent = SACAgent(obs_dim=3, action_dim=2, hidden_dims=[8])
    obs = np.array([0.1, -0.2, 0.3], dtype=np.float32)

    first = agent.select_action(obs, deterministic=True)
    second = agent.select_action(obs, deterministic=True)

    assert np.array_equal(first, second)

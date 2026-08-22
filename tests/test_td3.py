"""Tests for the Twin Delayed Deep Deterministic Policy Gradient (TD3) implementation."""

import numpy as np
import pytest
import torch
from torch import nn

from src.agents.td3_agent import (
    TD3Agent,
    compute_actor_loss,
    compute_critic_loss,
    compute_td_target,
    sample_action,
)
from src.networks.td3 import TD3ActorNetwork
from src.utils.batch import Batch


def make_batch(batch_size: int = 8) -> Batch:
    """Create a finite synthetic transition batch for unit tests."""
    return Batch(
        obs=torch.randn(batch_size, 3),
        action=torch.randn(batch_size, 2).tanh(),
        reward=torch.randn(batch_size, 1),
        next_obs=torch.randn(batch_size, 3),
        terminated=torch.zeros(batch_size, 1),
    )


def test_actor_outputs_bounded_actions_with_gradient():
    """The deterministic actor must preserve shapes, bounds, and gradients."""
    actor = TD3ActorNetwork(obs_dim=3, action_dim=2, hidden_dims=[16, 16])

    action = actor(torch.randn(8, 3))

    assert action.shape == (8, 2)
    assert torch.all(action.abs() <= 1.0)

    action.sum().backward()
    assert any(parameter.grad is not None for parameter in actor.parameters())


def test_sample_action_noise_is_disableable_and_clipped():
    """Zero exploration noise returns the actor's own action; large noise stays clipped to [-1, 1]."""
    actor = TD3ActorNetwork(obs_dim=3, action_dim=2, hidden_dims=[8])
    obs = torch.randn(8, 3)
    noise_rng = torch.Generator().manual_seed(0)

    with torch.no_grad():
        deterministic_action = actor(obs)
    noiseless = sample_action(actor, obs, act_noise=0.0, noise_rng=noise_rng)
    assert torch.equal(noiseless, deterministic_action)

    noisy = sample_action(actor, obs, act_noise=5.0, noise_rng=noise_rng)
    assert torch.all(noisy.abs() <= 1.0)
    assert not torch.equal(noisy, deterministic_action)


class ConstantCritic(nn.Module):
    """Critic test double returning one constant value per observation."""

    def __init__(self, value: float) -> None:
        """Store the scalar value returned by every forward pass."""
        super().__init__()
        self.value = value

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Return a batch-shaped tensor filled with the configured value."""
        return torch.full((obs.shape[0], 1), self.value, device=obs.device)


def test_td_target_does_not_bootstrap_terminated_transitions():
    """True terminal transitions must contribute no next-state value."""
    batch = make_batch(batch_size=4)
    batch = batch._replace(terminated=torch.ones(4, 1))
    target_actor = TD3ActorNetwork(obs_dim=3, action_dim=2, hidden_dims=[8])
    noise_rng = torch.Generator().manual_seed(0)

    target = compute_td_target(
        target_actor,
        ConstantCritic(3.0),
        ConstantCritic(4.0),
        batch,
        gamma=0.99,
        target_noise=0.2,
        noise_clip=0.5,
        noise_rng=noise_rng,
    )

    assert torch.equal(target, batch.reward)
    assert target.requires_grad is False


def test_td_target_bootstraps_from_minimum_target_critic():
    """Non-terminal targets must use the smaller twin-critic estimate."""
    batch = make_batch(batch_size=4)._replace(
        reward=torch.full((4, 1), 2.0), terminated=torch.zeros(4, 1)
    )
    target_actor = TD3ActorNetwork(obs_dim=3, action_dim=2, hidden_dims=[8])
    noise_rng = torch.Generator().manual_seed(0)

    target = compute_td_target(
        target_actor,
        ConstantCritic(3.0),
        ConstantCritic(4.0),
        batch,
        gamma=0.5,
        target_noise=0.0,
        noise_clip=0.5,
        noise_rng=noise_rng,
    )

    assert torch.allclose(target, torch.full((4, 1), 3.5))


def test_functional_losses_match_td3_objectives():
    """Standalone loss functions must match the documented TD3 equations."""
    batch = make_batch(batch_size=2)
    td_target = torch.tensor([[1.0], [2.0]])
    q1_loss, q2_loss, priority_errors = compute_critic_loss(
        ConstantCritic(0.0), ConstantCritic(1.0), batch, td_target, torch.ones(2, 1)
    )

    actor = TD3ActorNetwork(obs_dim=3, action_dim=2, hidden_dims=[8])
    actor_loss = compute_actor_loss(actor, ConstantCritic(2.0), batch)

    assert torch.equal(q1_loss, torch.tensor(2.5))
    assert torch.equal(q2_loss, torch.tensor(0.5))
    assert torch.allclose(priority_errors, torch.tensor([[0.5], [1.5]]))
    assert torch.allclose(actor_loss, torch.tensor(-2.0))


def test_agent_owns_independent_critics_and_frozen_matching_targets():
    """The agent must initialise independent critics and frozen target copies."""
    agent = TD3Agent(obs_dim=3, action_dim=2, hidden_dims=[16, 16])

    assert agent.q1 is not agent.q2
    assert agent.actor is not agent.target_actor
    assert all(not parameter.requires_grad for parameter in agent.target_q1.parameters())
    assert all(not parameter.requires_grad for parameter in agent.target_q2.parameters())
    assert all(not parameter.requires_grad for parameter in agent.target_actor.parameters())
    assert all(
        torch.equal(online, target)
        for online, target in zip(
            agent.q1.parameters(), agent.target_q1.parameters(), strict=True
        )
    )
    assert all(
        torch.equal(online, target)
        for online, target in zip(
            agent.q2.parameters(), agent.target_q2.parameters(), strict=True
        )
    )
    assert all(
        torch.equal(online, target)
        for online, target in zip(
            agent.actor.parameters(), agent.target_actor.parameters(), strict=True
        )
    )


def test_agent_preserves_documented_positional_learning_rate_contract():
    """Positional learning rates must map to their documented optimisers."""
    agent = TD3Agent(3, 2, [8], 1e-3, 2e-3)

    assert agent.actor_optimiser.param_groups[0]["lr"] == 1e-3
    assert agent.q1_optimiser.param_groups[0]["lr"] == 2e-3
    assert agent.q2_optimiser.param_groups[0]["lr"] == 2e-3


def test_agent_update_rejects_generic_call():
    """TD3 requires the split update_critic/update_actor interface, not the generic update()."""
    agent = TD3Agent(obs_dim=3, action_dim=2, hidden_dims=[8])

    with pytest.raises(NotImplementedError):
        agent.update(make_batch(), torch.ones(8, 1))


def test_agent_selects_bounded_action_and_completes_finite_critic_and_actor_update():
    """One end-to-end critic and actor update must return bounded and finite values."""
    agent = TD3Agent(obs_dim=3, action_dim=2, hidden_dims=[16, 16])

    action = agent.select_action(np.zeros(3, dtype=np.float32))
    critic_result = agent.update_critic(make_batch(), torch.ones(8, 1))
    actor_result = agent.update_actor(make_batch())

    assert action.shape == (2,)
    assert np.all(np.abs(action) <= 1.0)
    assert np.isfinite(critic_result.q1_loss)
    assert np.isfinite(critic_result.q2_loss)
    assert torch.all(torch.isfinite(critic_result.priority_errors))
    assert np.isfinite(actor_result.actor_loss)

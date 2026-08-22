"""Tests for the Soft Actor-Critic implementation."""

import numpy as np
import pytest
import torch
from torch import nn

from src.agents.sac_agent import SACAgent
from src.networks.common import polyak_update
from src.networks.sac import (
    SACActorNetwork,
    compute_actor_loss,
    compute_critic_loss,
    compute_td_target,
    compute_temperature_loss,
    sample_action,
)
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


def test_actor_outputs_bounded_actions_and_scalar_log_probabilities():
    """The stochastic actor must preserve shapes, bounds, and gradients."""
    actor = SACActorNetwork(obs_dim=3, action_dim=2, hidden_dims=[16, 16])

    mu, log_std = actor(torch.randn(8, 3))
    action, log_prob = sample_action(mu, log_std)

    assert mu.shape == (8, 2)
    assert log_std.shape == (8, 2)
    assert action.shape == (8, 2)
    assert log_prob.shape == (8, 1)
    assert torch.all(action.abs() <= 1.0)
    assert torch.all((-20.0 <= log_std) & (log_std <= 2.0))

    (-log_prob.mean()).backward()
    assert any(parameter.grad is not None for parameter in actor.parameters())


def test_deterministic_sample_is_tanh_mean():
    """Deterministic sampling must squash the Gaussian mean directly."""
    mu = torch.tensor([[0.0, 1.0]])

    action, log_prob = sample_action(mu, torch.zeros_like(mu), deterministic=True)

    assert torch.equal(action, torch.tanh(mu))
    assert torch.equal(log_prob, torch.zeros(1, 1))


def test_polyak_update_interpolates_parameters():
    """Polyak averaging must interpolate every target parameter."""
    online = nn.Linear(3, 2)
    target = nn.Linear(3, 2)
    with torch.no_grad():
        for parameter in online.parameters():
            parameter.fill_(1.0)
        for parameter in target.parameters():
            parameter.zero_()

    polyak_update(target, online, tau=0.25)

    assert all(
        torch.allclose(parameter, torch.full_like(parameter, 0.25))
        for parameter in target.parameters()
    )


@pytest.mark.parametrize("tau", [-0.01, 1.01])
def test_polyak_update_rejects_invalid_tau(tau: float):
    """Polyak updates must reject interpolation factors outside [0, 1]."""
    network = nn.Linear(3, 2)

    with pytest.raises(ValueError, match="tau"):
        polyak_update(network, network, tau)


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
    actor = SACActorNetwork(obs_dim=3, action_dim=2, hidden_dims=[8])

    target = compute_td_target(
        actor,
        ConstantCritic(3.0),
        ConstantCritic(4.0),
        batch,
        gamma=0.99,
        alpha=torch.tensor(0.2),
    )

    assert torch.equal(target, batch.reward)
    assert target.requires_grad is False


def test_td_target_bootstraps_from_minimum_target_critic():
    """Non-terminal targets must use the smaller twin-critic estimate."""
    batch = make_batch(batch_size=4)._replace(
        reward=torch.full((4, 1), 2.0), terminated=torch.zeros(4, 1)
    )
    actor = SACActorNetwork(obs_dim=3, action_dim=2, hidden_dims=[8])

    target = compute_td_target(
        actor,
        ConstantCritic(3.0),
        ConstantCritic(4.0),
        batch,
        gamma=0.5,
        alpha=torch.tensor(0.0),
    )

    assert torch.allclose(target, torch.full((4, 1), 3.5))


def test_functional_losses_match_sac_objectives():
    """Standalone loss functions must match the documented SAC equations."""
    batch = make_batch(batch_size=2)
    td_target = torch.tensor([[1.0], [2.0]])
    total, q1_loss, q2_loss, priority_errors = compute_critic_loss(
        ConstantCritic(0.0), ConstantCritic(1.0), batch, td_target, torch.ones(2, 1)
    )

    actor = SACActorNetwork(obs_dim=3, action_dim=2, hidden_dims=[8])
    alpha = torch.tensor(0.0, requires_grad=True)
    actor_loss, log_prob = compute_actor_loss(
        actor, ConstantCritic(2.0), ConstantCritic(3.0), batch.obs, alpha
    )

    log_alpha = torch.tensor(-1.0, requires_grad=True)
    temperature_loss = compute_temperature_loss(log_alpha, log_prob, -2.0)
    temperature_loss.backward()

    assert torch.equal(q1_loss, torch.tensor(2.5))
    assert torch.equal(q2_loss, torch.tensor(0.5))
    assert torch.equal(total, torch.tensor(3.0))
    assert torch.allclose(actor_loss, torch.tensor(-2.0))
    assert alpha.grad is None
    assert temperature_loss.ndim == 0
    assert log_alpha.grad is not None


def test_agent_owns_independent_critics_and_frozen_matching_targets():
    """The agent must initialise independent critics and frozen target copies."""
    agent = SACAgent(obs_dim=3, action_dim=2, hidden_dims=[16, 16])

    assert agent.q1 is not agent.q2
    assert all(
        not parameter.requires_grad for parameter in agent.target_q1.parameters()
    )
    assert all(
        not parameter.requires_grad for parameter in agent.target_q2.parameters()
    )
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
    assert agent.alpha.item() > 0.0


def test_agent_preserves_documented_positional_learning_rate_contract():
    """Positional learning rates must map to their documented optimisers."""
    agent = SACAgent(3, 2, [8], 1e-3, 2e-3, 3e-3)

    assert agent.actor_optimiser.param_groups[0]["lr"] == 1e-3
    assert agent.critic_optimiser.param_groups[0]["lr"] == 2e-3
    assert agent.temperature_optimiser.param_groups[0]["lr"] == 3e-3


def test_agent_selects_bounded_action_and_completes_finite_update():
    """One end-to-end agent update must return bounded and finite values."""
    agent = SACAgent(obs_dim=3, action_dim=2, hidden_dims=[16, 16])

    action = agent.select_action(np.zeros(3, dtype=np.float32))
    result = agent.update(make_batch(), torch.ones(8, 1))

    assert action.shape == (2,)
    assert np.all(np.abs(action) <= 1.0)
    assert all(
        np.isfinite(value)
        for value in (
            result.critic_loss,
            result.q1_loss,
            result.q2_loss,
            result.actor_loss,
            result.temperature_loss,
            result.alpha,
        )
    )

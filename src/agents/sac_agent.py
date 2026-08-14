"""Stateful Soft Actor-Critic agent orchestration."""

from copy import deepcopy
from math import log
from typing import NamedTuple

import numpy as np
import torch
from numpy.typing import ArrayLike
from torch import optim

from src.networks.common import QNetwork
from src.networks.sac import (
    ActorNetwork,
    compute_actor_loss,
    compute_critic_loss,
    compute_td_target,
    compute_temperature_loss,
    polyak_update,
    sample_action,
)
from src.utils.batch import Batch


class SACUpdateResult(NamedTuple):
    """Scalar diagnostics returned after one gradient update."""

    critic_loss: float
    q1_loss: float
    q2_loss: float
    actor_loss: float
    temperature_loss: float
    alpha: float
    priority_errors: torch.Tensor


class SACAgent:
    """Own SAC networks, optimisers, and update ordering."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dims: list[int],
        actor_lr: float = 3e-4,
        critic_lr: float = 3e-4,
        alpha_lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        initial_alpha: float = 0.2,
        target_entropy: float | None = None,
        device: torch.device | str = "cpu",
        *,
        activation: str = "relu",
    ) -> None:
        """Build the policy, twin critics, targets, and entropy temperature.

        gamma (γ): discount coefficient — self.gamma
        tau (τ): Polyak coefficient — self.tau
        initial_alpha (α_0): starting entropy-temperature, before the
            log-transform that produces self.log_alpha (log α).
        target_entropy (H_target): defaults to -action_dim; self.target_entropy.
        """
        if initial_alpha <= 0.0:
            raise ValueError("initial_alpha must be positive.")
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be between 0 and 1.")
        if not 0.0 <= tau <= 1.0:
            raise ValueError("tau must be between 0 and 1.")

        self.device = torch.device(device)
        self.gamma = gamma
        self.tau = tau

        # The standard SAC target asks for roughly one nat of entropy per
        # action dimension while permitting an explicit experiment override.
        self.target_entropy = (
            -float(action_dim) if target_entropy is None else target_entropy
        )

        # self.actor (π_w): the trained policy. self.q1, self.q2 (θ_1, θ_2):
        # the twin online critics.
        self.actor = ActorNetwork(
            obs_dim, action_dim, hidden_dims, activation=activation
        ).to(self.device)
        self.q1 = QNetwork(obs_dim, action_dim, hidden_dims, activation).to(self.device)
        self.q2 = QNetwork(obs_dim, action_dim, hidden_dims, activation).to(self.device)

        # self.target_q1, self.target_q2 (θ_targ_1, θ_targ_2):
        # θ_targ_i ← θ_i (copied targets; no optimiser steps).
        self.target_q1 = deepcopy(self.q1).requires_grad_(False)
        self.target_q2 = deepcopy(self.q2).requires_grad_(False)

        self.actor_optimiser = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimiser = optim.Adam(
            [*self.q1.parameters(), *self.q2.parameters()], lr=critic_lr
        )

        # self.log_alpha (log α): optimising in log-space keeps
        # α = exp(log α) (self.alpha, below) strictly positive.
        self.log_alpha = torch.tensor(
            log(initial_alpha),
            dtype=torch.float32,
            device=self.device,
            requires_grad=True,
        )
        self.temperature_optimiser = optim.Adam([self.log_alpha], lr=alpha_lr)

    @property
    def alpha(self) -> torch.Tensor:
        """Return α = exp(log α)."""
        return self.log_alpha.exp()

    def select_action(self, obs: ArrayLike, deterministic: bool = False) -> np.ndarray:
        """Return a = A_w^env(s, Ξ), Ξ~N(0,I) (Ξ=0 when deterministic).

        obs (s): one flattened observation. self.actor is π_w.
        """
        obs_tensor = torch.as_tensor(
            obs, dtype=torch.float32, device=self.device
        ).reshape(1, -1)
        with torch.no_grad():
            action, _ = sample_action(
                *self.actor(obs_tensor), deterministic=deterministic
            )
        return action.squeeze(0).cpu().numpy()

    def update(self, batch: Batch, weights: torch.Tensor) -> SACUpdateResult:
        """Perform one critic, actor, temperature, and target-network update.

        batch (S,A,R,S',T): one sampled transition batch (see `Batch`).
        weights (ω_j): importance-sampling weights attached to `batch` by
            whichever replay buffer produced it — all ones under uniform
            replay, the real correction under prioritised replay.
        """
        batch = Batch(*(tensor.to(self.device) for tensor in batch))
        weights = weights.to(self.device)

        # Y_j = R_{j+1} + γ(1-T_j)·G'_j, using frozen target critics.
        td_target = compute_td_target(
            self.actor,
            self.target_q1,
            self.target_q2,
            batch,
            self.gamma,
            self.alpha.detach(),
        )
        # L_i = mean(ω_j · e_{i,j}²), i ∈ {1,2}.
        critic_loss, q1_loss, q2_loss, priority_errors = compute_critic_loss(
            self.q1, self.q2, batch, td_target, weights
        )

        self.critic_optimiser.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimiser.step()

        # Freeze critic parameters during the actor step while preserving the
        # gradient through Q(s, actor(s)) back to the actor itself.
        for parameter in (*self.q1.parameters(), *self.q2.parameters()):
            parameter.requires_grad_(False)
        try:
            # L_actor = mean(α log π(A|S) - min_i Q_i(S,A)).
            actor_loss, log_prob = compute_actor_loss(
                self.actor, self.q1, self.q2, batch.obs, self.alpha
            )
            self.actor_optimiser.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_optimiser.step()
        finally:
            for parameter in (*self.q1.parameters(), *self.q2.parameters()):
                parameter.requires_grad_(True)

        # Auto-tuned entropy temperature (SAC-v2)
        temperature_loss = compute_temperature_loss(
            self.log_alpha, log_prob, self.target_entropy
        )
        self.temperature_optimiser.zero_grad(set_to_none=True)
        temperature_loss.backward()
        self.temperature_optimiser.step()

        # θ_targ_i ← ρ·θ_targ_i + (1-τ)·θ_i.
        polyak_update(self.target_q1, self.q1, self.tau)
        polyak_update(self.target_q2, self.q2, self.tau)

        return SACUpdateResult(
            critic_loss=critic_loss.item(),
            q1_loss=q1_loss.item(),
            q2_loss=q2_loss.item(),
            actor_loss=actor_loss.item(),
            temperature_loss=temperature_loss.item(),
            alpha=self.alpha.item(),
            priority_errors=priority_errors,
        )

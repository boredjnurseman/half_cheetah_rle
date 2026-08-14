"""Neural networks and functional objectives for Soft Actor-Critic."""

from itertools import pairwise

import torch
from torch import nn

from src.utils.batch import Batch

from .common import QNetwork, get_activation_builder


class ActorNetwork(nn.Module):
    """Gaussian policy whose samples are squashed into ``[-1, 1]``."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dims: list[int],
        activation: str = "relu",
        log_std_bounds: tuple[float, float] = (-20.0, 2.0),
    ) -> None:
        """Build a Gaussian policy head with bounded log standard deviation."""
        super().__init__()

        if obs_dim <= 0:
            raise ValueError("obs_dim must be positive.")
        if action_dim <= 0:
            raise ValueError("action_dim must be positive.")
        if not hidden_dims:
            raise ValueError("Must specify at least one hidden layer.")
        if any(width <= 0 for width in hidden_dims):
            raise ValueError("Hidden-layer widths must be positive.")

        log_std_min, log_std_max = log_std_bounds
        if log_std_min >= log_std_max:
            raise ValueError("log_std_min must be less than log_std_max.")

        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_dims = tuple(hidden_dims)
        self.activation_name = activation.lower()
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

        activation_builder = get_activation_builder(self.activation_name)
        dimensions = [obs_dim, *self.hidden_dims]
        layers: list[nn.Module] = []
        for input_width, output_width in pairwise(dimensions):
            layers.extend((nn.Linear(input_width, output_width), activation_builder()))
        layers.append(nn.Linear(dimensions[-1], 2 * action_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return μ_w(s), log σ_w(s): the policy's Gaussian parameters.

        obs (s): batch of flattened observations.
        mu (μ_w(s)), log_std (log σ_w(s), clamped to
        [log_std_min, log_std_max]): consumed by `sample_action`.
        """
        mu, raw_log_std = self.network(obs).chunk(2, dim=-1)
        log_std = self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) * (
            torch.tanh(raw_log_std) + 1.0
        )
        return mu, log_std


def sample_action(
    mu: torch.Tensor,
    log_std: torch.Tensor,
    deterministic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return A_w^env(s,Ξ) = tanh(μ + σ·Ξ), Ξ~N(0,I), and its corrected log π.

    mu (μ_w(s)), log_std (log σ_w(s)): from `ActorNetwork.forward`.
    deterministic=True sets Ξ=0 (evaluation; see `SACAgent.select_action`).
    """
    if deterministic:
        action = torch.tanh(mu)
        return action, torch.zeros_like(mu).sum(dim=-1, keepdim=True)

    distribution = torch.distributions.Normal(mu, log_std.exp())
    pre_tanh_action = distribution.rsample()
    action = torch.tanh(pre_tanh_action)
    log_prob = distribution.log_prob(pre_tanh_action).sum(dim=-1, keepdim=True)
    squash_correction = torch.log(1.0 - action.square() + 1e-6).sum(
        dim=-1, keepdim=True
    )
    return action, log_prob - squash_correction


def polyak_update(target_net: nn.Module, online_net: nn.Module, tau: float) -> None:
    """Apply θ_target ← (1 - τ)θ_target + τθ_online.

    target_net (θ_target): frozen network read by `compute_td_target`;
        nudged toward `online_net` each call, never trained by backprop.
    online_net (θ_online): the live, gradient-trained network being tracked.
    tau (τ): smoothing coefficient — how much of `online_net` blends in
        per call.
    """
    if not 0.0 <= tau <= 1.0:
        raise ValueError("tau must be between 0 and 1.")

    with torch.no_grad():
        for target_param, online_param in zip(
            target_net.parameters(), online_net.parameters(), strict=True
        ):
            target_param.lerp_(online_param, tau)


def compute_td_target(
    actor: ActorNetwork,
    target_q1: QNetwork,
    target_q2: QNetwork,
    batch: Batch,
    gamma: float,
    alpha: torch.Tensor,
) -> torch.Tensor:
    """Return Y_j = R_{j+1} + γ(1-T_j)(min_i Q'_i(S',A') - α log π(A'|S')).

    actor (π_w): samples A' = A_w^env(S', Ξ') for the next-state bootstrap.
    target_q1, target_q2 (θ_targ_1, θ_targ_2): frozen critics — the whole
        function runs under `no_grad`, so nothing here is backpropagated.
    batch: supplies R_{j+1} (reward), S' (next_obs), T_j (terminated).
    gamma (γ), alpha (α): discount and entropy-temperature.
    """
    with torch.no_grad():
        next_action, next_log_prob = sample_action(*actor(batch.next_obs))
        next_q = torch.minimum(
            target_q1(batch.next_obs, next_action),
            target_q2(batch.next_obs, next_action),
        )
        return batch.reward + gamma * (1.0 - batch.terminated.float()) * (
            next_q - alpha * next_log_prob
        )


def compute_critic_loss(
    q1: QNetwork,
    q2: QNetwork,
    batch: Batch,
    td_target: torch.Tensor,
    sample_weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return L_i = mean(ω_j·e_{i,j}²) for i∈{1,2}, their sum, and
    per-transition priority errors for replay-priority updates.

    q1, q2 (θ_1, θ_2): the online critics being fit to `td_target`.
    td_target (Y_j): from `compute_td_target`.
    sample_weights (ω_j): importance-sampling weights (all ones under
        uniform replay). e_{i,j} = Q_i(S_j,A_j) - Y_j.
    """
    q1_residual = q1(batch.obs, batch.action) - td_target
    q2_residual = q2(batch.obs, batch.action) - td_target

    # Weight applied after squaring: mean(ω_j * e_j²), not mean((ω_j * e_j)²).
    q1_loss = (sample_weights * q1_residual.square()).mean()
    q2_loss = (sample_weights * q2_residual.square()).mean()

    # Per-transition priority: average of both critics' error magnitude.
    # Detached since this is not a part of the backward pass
    priority_errors = 0.5 * (
        q1_residual.detach().abs() + q2_residual.detach().abs()
    )

    return q1_loss + q2_loss, q1_loss, q2_loss, priority_errors


def compute_actor_loss(
    actor: ActorNetwork,
    q1: QNetwork,
    q2: QNetwork,
    obs: torch.Tensor,
    alpha: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return L_actor = mean(α log π(A|S) - min_i Q_i(S,A)) and log π.

    actor (π_w): the policy being trained; samples A = A_w^env(S,Ξ).
    q1, q2 (θ_1, θ_2): frozen for this call (see `SACAgent.update`) so
        gradients flow only into `actor`, not the critics.
    obs (S), alpha (α): batch observations and entropy-temperature.
    """
    action, log_prob = sample_action(*actor(obs))
    q_value = torch.minimum(q1(obs, action), q2(obs, action))
    return (alpha.detach() * log_prob - q_value).mean(), log_prob


def compute_temperature_loss(
    log_alpha: torch.Tensor,
    log_prob: torch.Tensor,
    target_entropy: float,
) -> torch.Tensor:
    """Return L_α = -mean(log α · stop_gradient(log π + H_target)).

    log_alpha (log α): the trainable parameter (α = exp(log α), see
        `SACAgent.alpha`). This is SAC-v2's automatic entropy tuning.
    log_prob (log π), target_entropy (H_target): pushes α up when entropy
        is below target, down when above.
    """
    return -(log_alpha * (log_prob + target_entropy).detach()).mean()

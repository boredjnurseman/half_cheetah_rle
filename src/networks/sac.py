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
        """Return the Gaussian mean and bounded log standard deviation."""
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
    """Return a tanh-squashed action and its corrected log probability."""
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


def soft_update(target_net: nn.Module, online_net: nn.Module, tau: float) -> None:
    """Apply Polyak averaging from an online network to its target."""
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
    """Calculate the entropy-adjusted Bellman target without gradients."""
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the combined and individual twin-critic losses."""
    q1_loss = (q1(batch.obs, batch.action) - td_target).square().mean()
    q2_loss = (q2(batch.obs, batch.action) - td_target).square().mean()
    return q1_loss + q2_loss, q1_loss, q2_loss


def compute_actor_loss(
    actor: ActorNetwork,
    q1: QNetwork,
    q2: QNetwork,
    obs: torch.Tensor,
    alpha: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the entropy-regularised policy loss and sampled log probability."""
    action, log_prob = sample_action(*actor(obs))
    q_value = torch.minimum(q1(obs, action), q2(obs, action))
    return (alpha.detach() * log_prob - q_value).mean(), log_prob


def compute_temperature_loss(
    log_alpha: torch.Tensor,
    log_prob: torch.Tensor,
    target_entropy: float,
) -> torch.Tensor:
    """Return the automatic entropy-temperature objective."""
    return -(log_alpha * (log_prob + target_entropy).detach()).mean()

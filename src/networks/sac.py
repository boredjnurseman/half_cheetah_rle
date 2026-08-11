"""Soft Actor-Critic network implementation location."""

from copy import deepcopy
from itertools import pairwise

import torch
from torch import nn
import torch.nn.functional as F

from .common import QNetwork, get_activation_builder
from src.utils.replay_buffer import ReplayBuffer, Batch

class ActorNetwork(nn.Module):
	def __init__(
			self,
			obs_dim: int,
			action_dim: int,
			hidden_dims: list[int],
			activation: str = "relu",
			log_std_bounds: tuple[float, float] = (-20.0, 2.0),
	) -> None:
		super().__init__()

		if obs_dim <= 0:
			raise ValueError("obs_dim must be positive.")
		if action_dim <= 0:
			raise ValueError("action_dim must be positive.")
		if not hidden_dims:
			raise ValueError("Must specify at least one hidden layer.")
		if any(width <= 0 for width in hidden_dims):
			raise ValueError("Hidden-layer widths must be positive.")

		self.obs_dim = obs_dim
		self.action_dim = action_dim
		self.hidden_dims = tuple(hidden_dims)
		self.activation_name = activation.lower()
		self.log_std_min, self.log_std_max = log_std_bounds

		if self.log_std_min > self.log_std_max:
			raise ValueError("log_std_min must be less than log_std_max.")

		# Fetch the selected activation class, such as nn.ReLU or nn.GELU.
		activation_builder = get_activation_builder(self.activation_name)


		# For example, hidden_dims=[256, 256] produces the dimension sequence:
		# (obs_dim) -> 256 -> 256.
		dimensions = [obs_dim, *self.hidden_dims]

		# Dynamically construct each hidden linear layer.
		layers: list[nn.Module] = []
		for input_width, output_width in pairwise(dimensions):
			layers.append(nn.Linear(input_width, output_width))

			# Introduce nonlinearity by creating a fresh instance of the
			# selected activation function after every hidden linear layer.
			layers.append(activation_builder())

		# Produce one scalar Q-value for each observation-action pair.
		# No activation is applied here because Q-values are unbounded.
		layers.append(nn.Linear(dimensions[-1], 2 * action_dim))

		self.actor = nn.Sequential(*layers)

	def forward(
			self,
			obs: torch.Tensor,
	) -> tuple[torch.Tensor, torch.Tensor]:
		features = self.actor(obs)
		mu, log_std = features.chunk(2, dim=-1)

		# Apply a smooth transformation to log_std to prevent
		# gradient saturation at the boundary values (Yarats, 2019)
		log_std = (
				self.log_std_min + 0.5
				* (self.log_std_max - self.log_std_min)
				* (torch.tanh(log_std) + 1)
		)

		return mu, log_std


def sample_action(
		mu: torch.Tensor,
		log_std: torch.Tensor,
		deterministic: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
	"""Pure function: maps Gaussian parameters to squashed actions and log probabilities."""
	if deterministic:
		action = torch.tanh(mu)
		return action, torch.zeros_like(mu).sum(dim=-1, keepdim=True)

	std = log_std.exp()
	dist = torch.distributions.Normal(mu, std)

	# Reparameterisation trick: z = mu + std * epsilon
	x_t = dist.rsample()
	action = torch.tanh(x_t)

	# Calculate log probability with Jacobi correction for tan-h squashing
	log_prob = dist.log_prob(x_t).sum(dim=-1, keepdim=True)
	# Numerical stability epsilon prevents log(0)
	squash_correction = torch.log(1.0 - action.pow(2) + 1e-6).sum(dim=-1, keepdim=True)
	log_prob -= squash_correction

	return action, log_prob


def soft_update(target_net: nn.Module, online_net: nn.Module, tau: float) -> None:
	"""Polyak averaging: target = tau * online + (1 - tau) * target."""
	with torch.no_grad():
		for target_param, online_param in zip(target_net.parameters(), online_net.parameters()):
			# lerp_ computes: target + tau * (online - target)
			target_param.data.lerp_(online_param.data, tau)


def compute_critic_loss(
		actor: ActorNetwork,
		critic1: QNetwork,
		critic2: QNetwork,
		target_critic1: QNetwork,
		target_critic2: QNetwork,
		batch: Batch,
		gamma: float,
		alpha: float,
) -> tuple[torch.Tensor, torch.Tensor]:
	"""Computes individual losses for twin critics."""
	obs, action, reward, next_obs, terminated = (
		batch.obs, batch.action, batch.reward, batch.next_obs, batch.terminated
	)

	with torch.no_grad():
		# Star-unpack (mu, log_std) returned by the actor
		next_action, next_log_prob = sample_action(*actor(next_obs))

		# Clipped double Q-learning target
		target_q1 = target_critic1(next_obs, next_action)
		target_q2 = target_critic2(next_obs, next_action)
		next_q = torch.minimum(target_q1, target_q2)

		# Soft Bellman target
		target = reward + gamma * (1 - terminated.float()) * (next_q - alpha * next_log_prob)

	# Compute MSE loss for both critics against the shared target
	critic1_loss = F.mse_loss(critic1(obs, action), target)
	critic2_loss = F.mse_loss(critic2(obs, action), target)

	return critic1_loss, critic2_loss
"""Deep Deterministic Policy Gradient agent."""

from copy import deepcopy

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import ArrayLike
from torch import optim

from src.networks.common import QNetwork, polyak_update
from src.networks.ddpg import DDActorNetwork
from src.utils.batch import Batch

from .agent_interface import IDetermAgent
from .update_result import DDPGUpdateResult

_LOSS: set[str] = {
    "mse", # squared error
    "huber" # huber loss 
}

def compute_actor_loss(
    actor: DDActorNetwork,
    critic: QNetwork,
    batch: Batch
) -> torch.Tensor:
    """Return L = mean(q(s, mu(s)))
    
    Applying gradient ascent for actor backpropagation
    """
    pred_action = actor(batch.obs)
    q_values = critic(batch.obs, pred_action)
    
    # gradient ascent hence the negation on the loss
    actor_loss = -q_values.mean()
    
    return actor_loss

def compute_critic_loss(
    critic: QNetwork,
    batch: Batch,
    td_target: torch.Tensor,
    sample_weights: torch.Tensor,
    loss: str = "mse",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return L = mean(ω_j·e_j²) and per-transition priority 
    errors for replay-priority updates.
    
    critic (θ_1): the online critics being fit to `td_target`.
    td_target (Y_j): from `compute_td_target`.
    sample_weights (ω_j): importance-sampling weights (all ones under
        uniform replay). e_{i,j} = Q_i(S_j,A_j) - Y_j.
    """
    current_q = critic(batch.obs, batch.action)
    
    # raw errors, elementwise, between target and network output
    if loss == "mse":
        elementwise_loss = F.mse_loss(current_q, td_target, reduction='none')
    else:
        elementwise_loss = F.huber_loss(current_q, td_target, reduction='none')
    
    # applying priority experience replay weights to get loss_per
    critic_loss = (sample_weights * elementwise_loss).mean()
    
    # priority errors for update to buffer
    # detached since this is not a part of the backward pass
    priority_errors = (current_q - td_target).detach()
    
    return critic_loss, priority_errors

def compute_td_target(
    target_actor: DDActorNetwork,
    target_critic: QNetwork,
    batch: Batch,
    gamma: float,
) -> torch.Tensor:
    """Return y = r_j + gamma * q(s', mu(s', w), theta)"""
    with torch.no_grad():
        next_action = target_actor(batch.next_obs)
        target_q = target_critic(batch.next_obs, next_action)
    
    return batch.reward + gamma * (1.0 - batch.terminated.float()) * target_q
    
def sample_action(
    actor_network: DDActorNetwork,
    obs_tensor: torch.Tensor,
    act_noise: float,
    noise_rng: torch.Generator,
) -> torch.Tensor:
    """Return a normalised action from the actor with noise added for exploration."""
    with torch.no_grad():
        action = actor_network(obs_tensor)
        noise = torch.randn_like(action, generator=noise_rng) * act_noise
        
        # clip(mu(s) + e, a_low, a_high) to enforce [-1, 1] bounds
        noisy_action = torch.clamp(action + noise, min=-1.0, max=1.0)
    
    return noisy_action

class DDPGAgent(IDetermAgent):
    """Own DDPG networks, optimisers, and update ordering."""
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dims: list[int],
        actor_lr: float = 3e-4,
        critic_lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        act_noise: float = 0.1,
        noise_seed: int = 42,
        critic_loss: str = "mse",
        device: torch.device | str = "cpu",
        *,
        activation: str = "relu",
    ) -> None:
        """ Build the policy, critic and target networks.
        
        gamma (γ): discount coefficient — self.gamma
        tau (τ): Polyak coefficient — self.tau
        act_noise: Gaussian noise distribution std - self.act_noise
        """
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be between 0 and 1.")
        if not 0.0 <= tau <= 1.0:
            raise ValueError("tau must be between 0 and 1.")
        
        self.device = torch.device(device)
        self.gamma = gamma
        self.tau = tau
        self.act_noise = act_noise
        self.noise_rng = torch.Generator(device=self.device)
        self.noise_rng.manual_seed(noise_seed)
        
        if critic_loss not in _LOSS:
            raise ValueError(f"loss must be one of: {_LOSS}")
        
        self.critic_loss = critic_loss
        
        # create networks
        self.actor = DDActorNetwork(obs_dim, action_dim, hidden_dims, activation=activation).to(self.device)
        self.target_actor = deepcopy(self.actor).requires_grad_(False)
        self.actor_optimiser = optim.Adam(self.actor.parameters(), lr=actor_lr)
        
        self.critic = QNetwork(obs_dim, action_dim, hidden_dims, activation).to(self.device)
        self.target_critic = deepcopy(self.critic).requires_grad_(False)
        self.critic_optimiser = optim.Adam(self.critic.parameters(), lr=critic_lr)
        
    def select_action(self, obs: ArrayLike) -> np.ndarray:
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device).reshape(1, -1)
        action = sample_action(self.actor, obs_tensor, self.act_noise, self.noise_rng)
        
        return action.squeeze(0).cpu().numpy()
    
    def update(self, batch: Batch, weights: torch.Tensor) -> DDPGUpdateResult:
        batch = Batch(*(tensor.to(self.device) for tensor in batch))
        weights = weights.to(self.device)
        
        td_target = compute_td_target(
            self.target_actor,
            self.target_critic,
            batch,
            self.gamma
        )
        
        critic_loss, priority_errors = compute_critic_loss(
            self.critic,
            batch,
            td_target,
            weights,
            self.critic_loss
        )
        
        self.critic_optimiser.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimiser.step()
        
        # freeze critic parameters to prevent backprop on critic
        for param in self.critic.parameters():
            param.requires_grad = False
        
        try:
            actor_loss = compute_actor_loss(self.actor, self.critic, batch)
            
            self.actor_optimiser.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_optimiser.step()
        finally:
            # unfreeze critic parameters to allow future backprop
            for param in self.critic.parameters():
                param.requires_grad = True
            
        # θ_targ_i ← ρ·θ_targ_i + (1-τ)·θ_i.
        polyak_update(self.target_critic, self.critic, self.tau)
        polyak_update(self.target_actor, self.actor, self.tau)
        
        return DDPGUpdateResult(
            critic_loss=critic_loss.item(),
            actor_loss=actor_loss.item(),
            priority_errors=priority_errors,
        )
        
        
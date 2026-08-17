"""Twin Delayed Deep Deterministic Policy Gradient agent."""

from copy import deepcopy

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import ArrayLike
from torch import optim

from src.networks.common import QNetwork, polyak_update
from src.networks.ddpg import DDActorNetwork
from src.utils.batch import Batch

from .agent_interface import IDDAgent
from .update_result import ActorUpdateResult, CriticUpdateResult

_LOSS: set[str] = {
    "mse", # squared error
    "huber" # huber loss 
}

def compute_actor_loss(
    actor: DDActorNetwork,
    q1: QNetwork,
    batch: Batch
) -> torch.Tensor:
    """Return L = mean(q1(s, mu(s)))
    
    Applying gradient ascent for actor backpropagation.
    TD3 uses Q1 only for policy maximisation.
    """
    pred_action = actor(batch.obs)
    q_values = q1(batch.obs, pred_action)
    
    # gradient ascent hence the negation on the loss
    actor_loss = -q_values.mean()
    
    return actor_loss

def compute_critic_loss(
    q1: QNetwork,
    q2: QNetwork,
    batch: Batch,
    td_target: torch.Tensor,
    sample_weights: torch.Tensor,
    loss: str="mse"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return L = mean(ω_j·e_j²) for both critics and
    per transition priority errors for replay-priority updates."""
    current_q1 = q1(batch.obs, batch.action)
    current_q2 = q2(batch.obs, batch.action)
    
    # raw errors, elementwise
    if loss == "mse":
        q1_elementwise_loss = F.mse_loss(current_q1, td_target, reduction='none')
        q2_elementwise_loss = F.mse_loss(current_q2, td_target, reduction='none')
    else:
        q1_elementwise_loss = F.huber_loss(current_q1, td_target, reduction='none')
        q2_elementwise_loss = F.huber_loss(current_q2, td_target, reduction='none')
    
    # applying priority experience replay weights to get loss_per
    q1_loss = (sample_weights * q1_elementwise_loss).mean()
    q2_loss = (sample_weights * q2_elementwise_loss).mean()
    
    # per-transition priority: average of both critics' error magnitude.
    # Detached since this is not a part of the backward pass. Absolute
    # value is essential here, not cosmetic: without it, a critic that
    # overestimates and one that underestimates by similar amounts (e.g.
    # +3 and -3) would average to a near-zero priority despite both
    # critics being equally wrong about this transition.
    priority_errors = 0.5 * (
        (current_q1 - td_target).detach().abs() + (current_q2 - td_target).detach().abs()
    )
    
    return q1_loss, q2_loss, priority_errors

def compute_td_target(
    target_actor: DDActorNetwork,
    target_q1: QNetwork,
    target_q2: QNetwork,
    batch: Batch,
    gamma: float,
    target_noise: float,
    noise_clip: float,
    noise_rng: torch.Generator,
) -> torch.Tensor:
    """Return y = r_j + gamma * min(q_1(s', t_a, q_2(s', t_a)"""
    with torch.no_grad():
        # first calculate the target action. clipped noise is 
        # applied to target action for target policy smoothing.
        next_action = target_actor(batch.next_obs)
        noise = torch.randn_like(next_action, generator=noise_rng) * target_noise
        clipped_noise = torch.clamp(noise, min=-noise_clip, max=noise_clip)
        noisy_target_action = torch.clamp(next_action + clipped_noise, min=-1.0, max=1.0)
        
        # per target critic
        target_q1_val = target_q1(batch.next_obs, noisy_target_action)
        target_q2_val = target_q2(batch.next_obs, noisy_target_action)
        target_q = torch.minimum(target_q1_val, target_q2_val)
    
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

class TD3Agent(IDDAgent):
    """Own TD3 networks, optimisers, and update ordering."""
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
        target_noise: float = 0.2,
        noise_seed: int = 42,
        noise_clip: float = 0.5,
        critic_loss: str = "mse",
        device: torch.device | str = "cpu",
        *,
        activation: str = "relu",
    ) -> None:
        """ Build the policy, critic and target networks.
        
        gamma (γ): discount coefficient — self.gamma
        tau (τ): Polyak coefficient — self.tau
        act_noise: Actor gaussian noise distribution std - self.act_noise
        target_noise: Critic gaussian noise distribution std - std.target_noise
        noise_clip: Noise boundaries - std.noise_clip
        """
        
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be between 0 and 1.")
        if not 0.0 <= tau <= 1.0:
            raise ValueError("tau must be between 0 and 1.")
        
        self.device = torch.device(device)
        self.gamma = gamma
        self.tau = tau
        self.act_noise = act_noise
        self.target_noise = target_noise
        self.noise_clip = noise_clip
        self.noise_rng = torch.Generator(device=self.device)
        self.noise_rng.manual_seed(noise_seed)
        
        if critic_loss not in _LOSS:
            raise ValueError(f"loss must be one of: {_LOSS}")
        
        self.critic_loss = critic_loss
        
        # create networks
        self.actor = DDActorNetwork(obs_dim, action_dim, hidden_dims, activation=activation).to(self.device)
        self.target_actor = deepcopy(self.actor).requires_grad_(False)
        self.actor_optimiser = optim.Adam(self.actor.parameters(), lr=actor_lr)
        
        self.q1 = QNetwork(obs_dim, action_dim, hidden_dims, activation).to(self.device)
        self.q2 = QNetwork(obs_dim, action_dim, hidden_dims, activation).to(self.device)
        self.target_q1 = deepcopy(self.q1).requires_grad_(False)
        self.target_q2 = deepcopy(self.q2).requires_grad_(False)
        self.q1_optimiser = optim.Adam(self.q1.parameters(), lr=critic_lr)
        self.q2_optimiser = optim.Adam(self.q2.parameters(), lr=critic_lr)
    
    def select_action(self, obs: ArrayLike) -> np.ndarray:
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device).reshape(1, -1)
        action = sample_action(self.actor, obs_tensor, self.act_noise, self.noise_rng)

        return action.squeeze(0).cpu().numpy()
    
    def update(self, batch, weight):
        raise NotImplementedError(
            "TD3Agent splits updates into update_critic/update_actor so the "
            "caller can apply the policy-delay schedule; call those "
            "directly instead of update()."
        )
    
    def update_critic(self, batch: Batch, weights: torch.Tensor) -> CriticUpdateResult:
        batch = Batch(*(tensor.to(self.device) for tensor in batch))
        weights = weights.to(self.device)
        
        td_target = compute_td_target(
            self.target_actor,
            self.target_q1,
            self.target_q2,
            batch,
            self.gamma,
            self.target_noise,
            self.noise_clip,
            self.noise_rng
        )
        
        q1_loss, q2_loss, priority_errors = compute_critic_loss(
            self.q1,
            self.q2,
            batch,
            td_target,
            weights,
            self.critic_loss
        )
        
        self.q1_optimiser.zero_grad(set_to_none=True)
        q1_loss.backward()
        self.q1_optimiser.step()
        
        self.q2_optimiser.zero_grad(set_to_none=True)
        q2_loss.backward()
        self.q2_optimiser.step()
        
        return CriticUpdateResult(
            q1_loss=q1_loss.item(),
            q2_loss=q2_loss.item(),
            priority_errors=priority_errors,
        )
        
    def update_actor(self, batch: Batch) -> ActorUpdateResult:
        """Perform one actor and target-networks update.
        
        batch (S,A,R,S',T): one sampled transition batch (see `Batch`).
        Updates only use q1 network.
        """
        # freeze q1 parameters to prevent backprop on critic
        for param in self.q1.parameters():
            param.requires_grad = False
        
        try:
            actor_loss = compute_actor_loss(self.actor, self.q1, batch)
        
            self.actor_optimiser.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_optimiser.step()
        finally:
            # unfreeze q1 parameters to allow future backprop
            for param in self.q1.parameters():
                param.requires_grad = True
        
        # update targets now
        # θ_targ_i ← (1-τ)·θ_targ_i + τ·θ_i (see `polyak_update`).
        polyak_update(self.target_q1, self.q1, self.tau)
        polyak_update(self.target_q2, self.q2, self.tau)
        polyak_update(self.target_actor, self.actor, self.tau)
        
        return ActorUpdateResult(
            actor_loss=actor_loss.item()
        )
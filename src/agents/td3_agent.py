"""Twin Delayed Deep Deterministic Policy Gradient (TD3) orchestration.

The functional helpers below contain TD3's actor, critic, target, and
exploration calculations. ``TD3Agent`` owns the online and target networks,
optimisers, and the split critic/actor update interface needed to enforce
TD3's delayed policy-update schedule. Deterministic actor outputs and replay
actions are represented in the normalised ``[-1, 1]`` action space.
"""

from copy import deepcopy

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import ArrayLike
from torch import optim

from src.networks.common import QNetwork, polyak_update
from src.networks.td3 import TD3ActorNetwork
from src.utils.batch import Batch

from .agent_interface import IDDAgent
from .update_result import ActorUpdateResult, CriticUpdateResult

_LOSS: set[str] = {
    "mse",  # squared error
    "huber",  # Huber loss
}

def compute_actor_loss(
    actor: TD3ActorNetwork,
    q1: QNetwork,
    batch: Batch,
) -> torch.Tensor:
    """Return ``L_actor = -mean_j Q_1(s_j, μ(s_j))``.

    TD3 maximises the first critic's estimate of the deterministic policy.
    Optimisers minimise their loss, so the negative sign converts that
    maximisation objective into a scalar suitable for backpropagation.

    Args:
        actor (μ): Online deterministic actor mapping observations to
            normalised actions.
        q1 (Q_1): First online critic used for the delayed actor update.
        batch: Sampled transitions; only ``batch.obs`` is used here.

    Returns:
        A scalar actor loss whose gradient flows through ``q1`` into ``actor``.
    """
    # μ_w(s_j): deterministic action proposed by the online actor.
    pred_action = actor(batch.obs)
    # L_actor = -mean_j Q_1(s_j, μ_w(s_j)); TD3 deliberately uses Q1 only.
    q_values = q1(batch.obs, pred_action)
    actor_loss = -q_values.mean()
    return actor_loss

def compute_critic_loss(
    q1: QNetwork,
    q2: QNetwork,
    batch: Batch,
    td_target: torch.Tensor,
    sample_weights: torch.Tensor,
    loss: str = "mse",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return weighted critic losses and TD-error magnitudes.

    For each critic ``i ∈ {1, 2}``, the learner minimises
    ``L_i = mean_j(ω_j · ℓ(Q_i(s_j, a_j), y_j))`` where ``ℓ`` is MSE or
    Huber loss and ``ω_j`` is the replay sampler's importance-sampling weight.
    The returned priority is
    ``p_j = 0.5 · (|Q_1(s_j, a_j)-y_j| + |Q_2(s_j, a_j)-y_j|)``.

    Args:
        q1 (Q_1), q2 (Q_2): Online twin critics.
        batch (S, A, R, S', T): Sampled transition batch. ``S`` and ``A``
            provide the current observation-action pairs.
        td_target (y_j): Detached TD3 target for each sampled transition.
        sample_weights (ω_j): Importance-sampling weights, shaped like the
            per-transition losses. Uniform replay supplies all ones.
        loss: ``"mse"`` or ``"huber"`` for the elementwise critic loss.

    Returns:
        ``(q1_loss, q2_loss, priority_errors)``. Priority errors are detached
        because they update replay metadata rather than network parameters.
    """
    # Q_i(s_j, a_j): current estimates for the sampled replay actions.
    current_q1 = q1(batch.obs, batch.action)
    current_q2 = q2(batch.obs, batch.action)

    # ℓ(Q_i(s_j, a_j), y_j): retain one loss value per transition for PER.
    if loss == "mse":
        q1_elementwise_loss = F.mse_loss(current_q1, td_target, reduction="none")
        q2_elementwise_loss = F.mse_loss(current_q2, td_target, reduction="none")
    else:
        q1_elementwise_loss = F.huber_loss(current_q1, td_target, reduction="none")
        q2_elementwise_loss = F.huber_loss(current_q2, td_target, reduction="none")

    # L_i = mean_j(ω_j · ℓ_i,j); the weights correct non-uniform replay.
    q1_loss = (sample_weights * q1_elementwise_loss).mean()
    q2_loss = (sample_weights * q2_elementwise_loss).mean()

    # p_j = 0.5·(|Q_1-y| + |Q_2-y|), detached from both backward graphs.
    # Absolute error prevents opposite critic errors from cancelling in PER.
    priority_errors = 0.5 * (
        (current_q1 - td_target).detach().abs()
        + (current_q2 - td_target).detach().abs()
    )
    return q1_loss, q2_loss, priority_errors

def compute_td_target(
    target_actor: TD3ActorNetwork,
    target_q1: QNetwork,
    target_q2: QNetwork,
    batch: Batch,
    gamma: float,
    target_noise: float,
    noise_clip: float,
    noise_rng: torch.Generator,
) -> torch.Tensor:
    """Return the clipped, smoothed TD3 target ``y_j``.

    ``y_j = r_j + γ(1-T_j) min_i Q'_i(s'_j, a'_j)`` where
    ``a'_j = clip(μ'(s'_j) + clip(ε_j, -c, c), -1, 1)`` and
    ``ε_j ~ N(0, σ_target² I)``. The target actor and critics are frozen
    networks; this function therefore runs without constructing gradients.

    Args:
        target_actor (μ'): Polyak-averaged deterministic target actor.
        target_q1 (Q'_1), target_q2 (Q'_2): Polyak-averaged target critics.
        batch (S, A, R, S', T): Sampled transitions. ``T`` is the true
            termination flag; time-limit truncation remains bootstrappable.
        gamma (γ): Discount coefficient.
        target_noise (σ_target): Standard deviation of target-policy noise.
        noise_clip (c): Absolute bound applied to target-policy noise.
        noise_rng: Generator supplying reproducible target-noise samples.

    Returns:
        One scalar TD target per sampled transition, shaped ``(batch, 1)``.
    """
    with torch.no_grad():
        # a'_j = clip(μ'(s'_j) + clip(ε_j, -c, c), -1, 1): target smoothing.
        next_action = target_actor(batch.next_obs)
        noise = torch.randn_like(next_action, generator=noise_rng) * target_noise
        clipped_noise = torch.clamp(noise, min=-noise_clip, max=noise_clip)
        noisy_target_action = torch.clamp(next_action + clipped_noise, min=-1.0, max=1.0)

        # min_i Q'_i(s'_j, a'_j): clipped double-Q target to reduce overestimation.
        target_q1_val = target_q1(batch.next_obs, noisy_target_action)
        target_q2_val = target_q2(batch.next_obs, noisy_target_action)
        target_q = torch.minimum(target_q1_val, target_q2_val)

    # y_j = r_j + γ(1-T_j)·min_i Q'_i(s'_j, a'_j).
    return batch.reward + gamma * (1.0 - batch.terminated.float()) * target_q

def sample_action(
    actor_network: TD3ActorNetwork,
    obs_tensor: torch.Tensor,
    act_noise: float,
    noise_rng: torch.Generator,
) -> torch.Tensor:
    """Return a clipped normalised exploratory action.

    ``a_j = clip(μ(s_j) + η_j, -1, 1)`` with
    ``η_j ~ N(0, σ_action² I)``. The actor already applies ``tanh``; this
    helper adds the independent exploration noise used during training and
    keeps the result in the replay/environment normalised action space.

    Args:
        actor_network (μ): Online deterministic actor.
        obs_tensor: Observation batch shaped ``(batch, obs_dim)``.
        act_noise (σ_action): Exploration-noise standard deviation.
        noise_rng: Generator supplying reproducible exploration noise.

    Returns:
        Normalised actions in ``[-1, 1]`` with the same leading batch shape.
    """
    with torch.no_grad():
        action = actor_network(obs_tensor)
        noise = torch.randn_like(action, generator=noise_rng) * act_noise

        # clip(μ(s_j) + η_j, -1, 1): preserve the deterministic action bounds.
        noisy_action = torch.clamp(action + noise, min=-1.0, max=1.0)

    return noisy_action


class TD3Agent(IDDAgent):
    """Own TD3 networks, optimisers, and delayed update ordering.

    The online actor and twin critics are trained by gradient descent. Their
    Polyak-averaged target copies are used only to construct the smoothed TD
    target, and all three target networks are updated when the delayed actor
    update is requested by the training loop.
    """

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
        """Build online/target networks and their optimisers.

        Args:
            obs_dim: Number of flattened observation features.
            action_dim: Number of continuous action features.
            hidden_dims: Positive widths of the actor and critic hidden layers.
            actor_lr: Adam learning rate for the deterministic actor.
            critic_lr: Adam learning rate used independently by both critics.
            gamma (γ): Discount coefficient stored as ``self.gamma``.
            tau (τ): Polyak coefficient stored as ``self.tau``; target copies
                blend ``(1-τ)`` of their old value with ``τ`` of the online
                parameters whenever the delayed update runs.
            act_noise (σ_action): Exploration-noise standard deviation used by
                ``select_action``.
            target_noise (σ_target): Target-policy-smoothing noise standard
                deviation used by ``compute_td_target``.
            noise_seed: Seed for the agent-owned target/exploration generator.
            noise_clip (c): Absolute bound on target-policy noise.
            critic_loss: Elementwise critic loss, either ``"mse"`` or
                ``"huber"``.
            device: Device on which networks, tensors, and noise are placed.
            activation: Registered hidden-layer activation name.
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

        # self.actor (μ_w): online deterministic policy in normalised actions.
        self.actor = TD3ActorNetwork(obs_dim, action_dim, hidden_dims, activation=activation).to(self.device)
        self.target_actor = deepcopy(self.actor).requires_grad_(False)
        self.actor_optimiser = optim.Adam(self.actor.parameters(), lr=actor_lr)

        # self.q1, self.q2 (Q_1, Q_2): online twin critics.
        self.q1 = QNetwork(obs_dim, action_dim, hidden_dims, activation).to(self.device)
        self.q2 = QNetwork(obs_dim, action_dim, hidden_dims, activation).to(self.device)

        # Target critics are frozen copies used only in y_j construction.
        self.target_q1 = deepcopy(self.q1).requires_grad_(False)
        self.target_q2 = deepcopy(self.q2).requires_grad_(False)
        self.q1_optimiser = optim.Adam(self.q1.parameters(), lr=critic_lr)
        self.q2_optimiser = optim.Adam(self.q2.parameters(), lr=critic_lr)

    def select_action(self, obs: ArrayLike) -> np.ndarray:
        """Return ``a = clip(μ_w(s) + η, -1, 1)`` as a NumPy action.

        ``obs`` is one flattened observation. The online actor returns the
        deterministic normalised action ``μ_w(s)``; ``sample_action`` adds
        Gaussian exploration noise during training. Environment-specific
        bounds are applied by the training script's ``scale_action`` helper.
        """
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device).reshape(1, -1)
        action = sample_action(self.actor, obs_tensor, self.act_noise, self.noise_rng)

        return action.squeeze(0).cpu().numpy()

    def update(self, batch, weight):
        """Reject the generic update path because TD3 needs policy delay.

        The caller must invoke ``update_critic`` for every critic update and
        ``update_actor`` only on the configured delayed schedule. Keeping this
        method explicit prevents a generic training loop from silently
        omitting TD3's actor and target-network updates.
        """
        raise NotImplementedError(
            "TD3Agent splits updates into update_critic/update_actor so the "
            "caller can apply the policy-delay schedule; call those "
            "directly instead of update()."
        )

    def update_critic(self, batch: Batch, weights: torch.Tensor) -> CriticUpdateResult:
        """Perform one weighted twin-critic update.

        Args:
            batch (S, A, R, S', T): Sampled transition batch.
            weights (ω_j): Importance-sampling weights from replay.

        Returns:
            Critic losses and detached per-transition absolute TD errors for
            the next prioritised-replay update. Target networks are read but
            not updated here; the training loop controls the policy delay.
        """
        batch = Batch(*(tensor.to(self.device) for tensor in batch))
        weights = weights.to(self.device)

        # Y_j = R_j + γ(1-T_j)·min_i Q'_i(S'_j, a'_j), with target smoothing.
        td_target = compute_td_target(
            self.target_actor,
            self.target_q1,
            self.target_q2,
            batch,
            self.gamma,
            self.target_noise,
            self.noise_clip,
            self.noise_rng,
        )

        # L_i = mean_j(ω_j·ℓ(Q_i(S_j,A_j), Y_j)), i ∈ {1,2}.
        q1_loss, q2_loss, priority_errors = compute_critic_loss(
            self.q1,
            self.q2,
            batch,
            td_target,
            weights,
            self.critic_loss,
        )

        # Critics have separate optimisers, so each receives its own step.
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
        """Perform one delayed actor and target-network update.

        The actor minimises ``L_actor = -mean_j Q_1(S_j, μ(S_j))`` using Q1
        only, as required by TD3. Critic parameters are frozen while their
        differentiable input path remains active, then all target networks are
        Polyak-updated after the actor step.

        Args:
            batch (S, A, R, S', T): Sampled transition batch. Only ``S`` is
                used for the actor objective.

        Returns:
            The scalar actor loss after the optimiser step.
        """
        # Freeze Q1 weights while retaining ∂Q1/∂a so gradients reach μ_w.
        for param in self.q1.parameters():
            param.requires_grad = False

        try:
            actor_loss = compute_actor_loss(self.actor, self.q1, batch)

            self.actor_optimiser.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_optimiser.step()
        finally:
            # Restore Q1 for the next critic update.
            for param in self.q1.parameters():
                param.requires_grad = True

        # θ'_i ← (1-τ)·θ'_i + τ·θ_i: update targets only on delayed actor steps.
        polyak_update(self.target_q1, self.q1, self.tau)
        polyak_update(self.target_q2, self.q2, self.tau)
        polyak_update(self.target_actor, self.actor, self.tau)

        return ActorUpdateResult(
            actor_loss=actor_loss.item()
        )

"""Prioritised replay buffer kept separate from the uniform SAC workflow."""

import numpy as np
import torch

from .replay_buffer_base import ReplayBufferBase
from .replay_buffer_interface import IPriorityReplayBuffer
from .replay_sample import ReplaySample


class PrioritisedReplayBuffer(ReplayBufferBase, IPriorityReplayBuffer):
    """Replay buffer that samples transitions in proportion to TD error."""

    def __init__(
        self,
        env,
        capacity: int,
        alpha: float = 0.6,
        beta: float = 1,
        priority_floor: float = 1.0,
        rng: np.random.Generator | None = None,
        device: torch.device | str | None = None,
    ):
        """Initialise replay storage and per-transition error priorities."""
        super().__init__(env, capacity, rng, device)
        if alpha < 0 or alpha > 1:
            raise ValueError("alpha must be between [0, 1]")
        self._alpha = alpha
        if beta < 0 or beta > 1:
            raise ValueError("beta must be between [0, 1]")
        self._beta = beta
        if priority_floor <= 0:
            raise ValueError("priority floor must be positive")
        self._priority_floor = priority_floor
        self._errors = np.empty(
            (self._capacity, 1),
            dtype=np.float32,
        )

    @property
    def max_priority(self) -> float:
        """Return the highest stored priority, or 1.0 while still empty.

        New transitions haven't been evaluated by the critic yet, so they
        have no real TD error. Inserting them at the current max priority
        guarantees they get sampled (and given a real error) soon, instead
        of starting at the back of the queue with an arbitrary guess.
        """
        if self._buffer_size == 0:
            return 1.0
        return float(self._errors[: self._buffer_size].max())

    def _prev_top(self) -> int:
        """Returns the previous write pointer."""

        # Move backwards with modulo operator to obtain the previous write pointer.
        # Used to perform additional inserts following a preemptive increment.
        return (self._pointer_top - 1) % self._capacity

    def _get_transition_probabilities(self) -> np.ndarray:
        """Calculate transition probabilities"""
        
        # NumPy requires the sampling-probability array to be 1D
        priorities = self._errors[:self._buffer_size].reshape(-1)
        priorities = np.power(priorities, self._alpha)
        priorities = np.maximum(priorities, self._priority_floor)
        probabilities = priorities / priorities.sum() # P(i)
        
        return probabilities
        
    def _batch_indices(self, batch_size):
        """Draw priority-weighted indices without replacement.
        
        Following description of PER component of LA3P: https://arxiv.org/pdf/2209.00532
        
        Alpha smoothening allows for configurable prioritized sampling.
        alpha = 0 -> uniform, alpha = 1 -> max prioritized sampling.
        
        Priority floor is also configurable. All priorities below the floor 
        are treated equally.
        """
    
        probabilities = self._get_transition_probabilities()

        if batch_size > self._buffer_size:
            raise ValueError(
                "batch_size cannot exceed buffer size when sampling without replacement"
            )

        indices = self._rng.choice(self._buffer_size, batch_size, replace=False if self._alpha != 0 else True, p=probabilities)

        return indices

    def add_sample(self, obs, action, reward, next_obs, terminated, error):
        """Store one transition, overwriting the oldest entry when full.

        Args:
            obs: Current flattened observation.
            action: Continuous action applied in the current state.
            reward: Scalar reward produced by the environment.
            next_obs: Observation reached after applying ``action``.
            terminated: Gymnasium termination flag. This must not include the
                separate time-limit ``truncated`` flag.
            error: TD error used for prioritised sampling.

        Raises:
            ValueError: If an observation or action has the wrong number of
                flattened features.
        """
        super().add_sample(obs, action, reward, next_obs, terminated)

        index = self._prev_top()
        self._errors[index] = abs(error)

    def select_batch(self, batch_size) -> ReplaySample:
        """Sample transitions relative to priority and attach corrected
        importance sampling weights.

        TD error is used to represent the priority of a transition.
        Error is converted to relative probability prob(i) = error(i)/sum(errors)
        such that transitions with higher error are more likely to be sampled.

        """
        sample = super().select_batch(batch_size)

        # Importance sampling formula: (N * P(i)) ^ (-beta)
        # Original PER paper anneals beta from 0.4 to 1.0 (full correction).
        # Since PER is simply introduced as an algorithmic variation here,
        # beta is fixed at 1.0 (full correction).
        all_probabilities = self._get_transition_probabilities()
        batch_probabilities = all_probabilities[sample.indices]
        sampling_weights = np.power(self._buffer_size * batch_probabilities, -self._beta)
        normalised_weights = sampling_weights / sampling_weights.max()

        weights = torch.as_tensor(
            normalised_weights, dtype=torch.float32, device=self._device
        ).reshape(-1, 1)

        return sample._replace(weights=weights)

    def update_priorities(self, indices: np.ndarray, errors: torch.Tensor) -> None:
        """Refresh stored priorities for previously sampled transitions.

        Call this once per gradient update, after the critic has produced
        fresh TD errors for the batch `select_batch` just returned. Until
        this runs, those transitions keep sampling under their old (now
        stale) priorities from whenever they were last written.

        Args:
            indices: Buffer positions from a prior `ReplaySample.indices`,
                identifying which stored transitions to refresh.
            errors: Fresh per-transition TD errors for those same
                transitions, in the same order as `indices`.

        """
        # Detach the tensor from the autograd graph
        fresh_errors = errors.detach().cpu().numpy()

        # Priorities should reflect the magnitude of the errors
        # i.e., huge errors from either direction get resampled
        self._errors[indices] = np.abs(fresh_errors).reshape(-1, 1)

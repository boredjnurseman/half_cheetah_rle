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
        epsilon: np.float32 = 1e-6,
        rng: np.random.Generator | None = None,
        device: torch.device | str | None = None,
    ):
        """Initialise replay storage and per-transition error priorities."""
        super().__init__(env, capacity, rng, device)
        self._epsilon = epsilon
        self._errors = np.empty(
            (self._capacity, 1),
            dtype=np.float32,
        )

    def _prev_top(self) -> int:
        """Returns the previous write pointer."""

        # Move backwards with modulo operator to obtain the previous write pointer.
        # Used to perform additional inserts following a preemptive increment.
        return (self._pointer_top - 1) % self._capacity

    def _batch_indices(self, batch_size):
        """Draw priority-weighted indices without replacement."""
        # Each index is sampled relative to probability with
        # no replacement so high priority experiences are not
        # repeated sampled.
        # # NumPy requires the sampling-probability array to be 1D (jb)
        priorities = self._errors[: self._buffer_size].reshape(-1)
        priorities = np.maximum(priorities, self._epsilon)
        probabilities = priorities / priorities.sum()

        if batch_size > self._buffer_size:
            raise ValueError(
                "batch_size cannot exceed buffer size when sampling without replacement"
            )

        indices = self._rng.choice(
            self._buffer_size, batch_size, replace=False, p=probabilities
        )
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
        """Sample transitions relative to priority without replacement.

        TD error is used to represent the priority of a transition.
        Error is converted to relative probability prob(i) = error(i)/sum(errors)
        such that transitions with higher error are more likely to be sampled.

        Args:
            batch_size: Positive number of transitions to sample.

        Returns:
            A ``ReplaySample`` containing the transition batch, sampled buffer
            indices and unit importance-sampling weights. Returning this
            metadata keeps the training-loop interface compatible with a
            future prioritised replay implementation.

        Remarks:
            Priorities need to be updated following reduction of error after
            parameter update.

        Raises:
            ValueError: If the buffer is empty or ``batch_size`` is not
                positive.
        """
        return super().select_batch(batch_size)

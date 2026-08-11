"""Fixed-capacity replay storage and uniform minibatch sampling."""

from typing import NamedTuple

import numpy as np
import torch
from numpy.typing import ArrayLike

from .seeding import DEFAULT_SEEDS


class Batch(NamedTuple):
    """Tensor batch of one-step environment transitions.

    The ``terminated`` field contains Gymnasium termination flags only. It
    deliberately excludes time-limit truncation flags so SAC can bootstrap
    across truncated transitions.
    """

    obs: torch.Tensor
    action: torch.Tensor
    reward: torch.Tensor
    next_obs: torch.Tensor
    terminated: torch.Tensor


class ReplaySample(NamedTuple):
    """Transitions and metadata produced by replay-buffer sampling.

    Attributes:
        batch: The sampled environment transitions.
        indices: The physical buffer indices selected for this sample. A
            future prioritized sampler can use these indices to update the
            corresponding priorities after new TD errors are calculated.
        weights: Per-transition importance-sampling weights with shape
            ``(batch_size, 1)``. Uniform replay returns weights of one, so
            multiplying a loss by them does not change the result.
    """

    batch: Batch
    indices: np.ndarray
    weights: torch.Tensor


class ReplayBuffer:
    """Fixed-capacity circular replay buffer with uniform random sampling.

    Transitions are stored in CPU NumPy arrays.
    Once capacity is reached, new transitions overwrite the oldest entries.
    Sampled transitions are converted to float32 tensors on the configured device.

    Sampling is uniform with replacement. When no random generator is
    provided, a generator seeded from ``DEFAULT_SEEDS.replay`` is used.

    This implementation is based on the replay buffer from the original SAC
    release repository:
    https://github.com/haarnoja/sac/blob/master/sac/replay_buffers/simple_replay_buffer.py

    Args:
        env: Gymnasium environment providing observation and action spaces.
        capacity: Maximum number of transitions retained in the buffer.
        rng: NumPy generator used to sample indices. If omitted, a generator
            seeded from ``DEFAULT_SEEDS.replay`` is created.
        device: Device receiving sampled tensors. If omitted, the buffer uses
            CUDA, then MPS, then CPU according to availability.

    Raises:
        ValueError: If ``capacity`` is not positive.
    """

    def __init__(
        self,
        env,
        capacity: int,
        rng: np.random.Generator | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        # Flatten the environment-space shapes into feature counts.
        # For HalfCheetah-v5 these are 17 observation and 6 action features.
        self._obs_dim = int(np.prod(env.observation_space.shape))
        self._act_dim = int(np.prod(env.action_space.shape))

        # Capacity controls both allocated storage and circular wraparound.
        self._capacity = int(capacity)
        if self._capacity <= 0:
            raise ValueError("capacity must be positive")

        # Use an injected generator when supplied so callers can control
        # independent random streams. Otherwise use the reproducible project
        # seed as a deterministic fallback.
        self._rng = (
            rng if rng is not None else np.random.default_rng(DEFAULT_SEEDS.replay)
        )

        # Select the fastest available accelerator unless the caller requests
        # a specific PyTorch device.
        if device is None:
            device = (
                "cuda"
                if torch.cuda.is_available()
                else "mps"
                if torch.backends.mps.is_available()
                else "cpu"
            )

        self._device = torch.device(device)

        # `_pointer_top` is the next storage index to be written.
        # `_buffer_size` grows until capacity is reached and then remains fixed.
        self._pointer_top = 0
        self._buffer_size = 0

        # `np.empty` avoids unnecessary zero-initialisation. Unwritten rows
        # cannot be sampled because sampling is limited to `_buffer_size`.
        self.observations = np.empty(
            (self._capacity, self._obs_dim),
            dtype=np.float32,
        )
        self.actions = np.empty(
            (self._capacity, self._act_dim),
            dtype=np.float32,
        )
        self.next_observations = np.empty(
            (self._capacity, self._obs_dim),
            dtype=np.float32,
        )
        self.rewards = np.empty(
            (self._capacity, 1),
            dtype=np.float32,
        )
        self._terminals = np.empty(
            (self._capacity, 1),
            dtype=np.uint8,
        )

    def _increment(self) -> None:
        """Advance the circular write pointer and populated buffer size."""

        # Modulo wraparound reuses index zero after the final storage slot,
        # causing future additions to overwrite the oldest transitions.
        self._pointer_top = (self._pointer_top + 1) % self._capacity

        # Size increases only while unused storage remains. Once full, the
        # number of available transitions stays equal to capacity.
        if self._buffer_size < self._capacity:
            self._buffer_size += 1

    def add_sample(
        self,
        obs: ArrayLike,
        action: ArrayLike,
        reward: float,
        next_obs: ArrayLike,
        terminated: bool,
    ) -> None:
        """Store one transition, overwriting the oldest entry when full.

        Args:
            obs: Current flattened observation.
            action: Continuous action applied in the current state.
            reward: Scalar reward produced by the environment.
            next_obs: Observation reached after applying ``action``.
            terminated: Gymnasium termination flag. This must not include the
                separate time-limit ``truncated`` flag.

        Raises:
            ValueError: If an observation or action has the wrong number of
                flattened features.
        """

        # Flatten inputs once so both their feature counts and stored values
        # use the same representation as the preallocated arrays.
        obs_array = np.asarray(obs, dtype=np.float32).reshape(-1)
        action_array = np.asarray(action, dtype=np.float32).reshape(-1)
        next_obs_array = np.asarray(next_obs, dtype=np.float32).reshape(-1)

        # Explicit validation prevents NumPy from silently broadcasting an
        # undersized transition across a larger storage row.
        if obs_array.size != self._obs_dim:
            raise ValueError(
                f"obs has {obs_array.size} features; expected {self._obs_dim}"
            )

        if action_array.size != self._act_dim:
            raise ValueError(
                f"action has {action_array.size} features; expected {self._act_dim}"
            )

        if next_obs_array.size != self._obs_dim:
            raise ValueError(
                f"next_obs has {next_obs_array.size} features; expected {self._obs_dim}"
            )

        # All fields belonging to a transition are written at the same index
        # before advancing the circular pointer.
        index = self._pointer_top

        self.observations[index] = obs_array
        self.actions[index] = action_array
        self.rewards[index] = reward
        self.next_observations[index] = next_obs_array
        self._terminals[index] = terminated

        self._increment()

    def select_batch(self, batch_size: int) -> ReplaySample:
        """Sample transitions uniformly with replacement.

        Args:
            batch_size: Positive number of transitions to sample.

        Returns:
            A ``ReplaySample`` containing the transition batch, sampled buffer
            indices and unit importance-sampling weights. Returning this
            metadata keeps the training-loop interface compatible with a
            future prioritised replay implementation.

        Raises:
            ValueError: If the buffer is empty or ``batch_size`` is not
                positive.
        """

        if self._buffer_size == 0:
            raise ValueError("Cannot sample from empty buffer")

        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        # Each index is sampled independently, so a transition can appear
        # more than once within the same batch.
        indices = self._rng.integers(
            low=0,
            high=self._buffer_size,
            size=batch_size,
        )

        # Advanced NumPy indexing builds the selected CPU batch.
        # PyTorch then converts to float32 and transfers it to the configured device.
        def tensor(array: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(
                array[indices],
                dtype=torch.float32,
                device=self._device,
            )

        # Keep transition data separate from sampling metadata. The SAC update
        # can work with a clear Batch object, while ReplaySample carries the
        # extra information eventually required by prioritised replay.
        batch = Batch(
            obs=tensor(self.observations),
            action=tensor(self.actions),
            reward=tensor(self.rewards),
            next_obs=tensor(self.next_observations),
            terminated=tensor(self._terminals),
        )

        # Uniform replay gives every available transition the same sampling
        # probability. Its importance-sampling correction is therefore one.
        # A prioritised sampler can replace these with non-unit weights.
        weights = torch.ones(
            (batch_size, 1),
            dtype=torch.float32,
            device=self._device,
        )

        # Returning indices does not change how transitions are stored. It only
        # exposes which entries were sampled so their priorities can eventually
        # be updated after the learner calculates fresh TD errors.
        return ReplaySample(
            batch=batch,
            indices=indices,
            weights=weights,
        )

    def __len__(self) -> int:
        """Return the number of transitions currently available to sample."""

        return self._buffer_size

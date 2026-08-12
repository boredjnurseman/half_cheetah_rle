"""Uniform replay buffer implementation."""

import numpy as np
import torch

from .batch import Batch
from .replay_buffer_base import ReplayBufferBase
from .replay_buffer_interface import IReplayBuffer
from .replay_sample import ReplaySample

__all__ = ["Batch", "ReplayBuffer", "ReplaySample"]


class ReplayBuffer(ReplayBufferBase, IReplayBuffer):
    """Concrete replay buffer that samples uniformly with replacement."""

    def __init__(
        self,
        env,
        capacity: int,
        rng: np.random.Generator | None = None,
        device: torch.device | str | None = None,
    ):
        """Initialise uniform replay storage and its sampling generator."""
        super().__init__(env, capacity, rng, device)

    def _batch_indices(self, batch_size):
        """Draw independent uniform indices with replacement."""
        # Each index is sampled independently, so a transition can appear
        # more than once within the same batch.
        indices = self._rng.integers(
            low=0,
            high=self._buffer_size,
            size=batch_size,
        )
        return indices

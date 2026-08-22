"""Replay sample type containing transitions and sampling metadata."""

from typing import NamedTuple

import numpy as np
import torch

from ..batch import Batch


class ReplaySample(NamedTuple):
    """Transitions and metadata produced by replay-buffer sampling.

    Attributes:
        batch: The sampled environment transitions.
        indices: The physical buffer indices selected for this sample. A
            future prioritised sampler can use these indices to update the
            corresponding priorities after new TD errors are calculated.
        weights: Per-transition importance-sampling weights with shape
            ``(batch_size, 1)``. Uniform replay returns weights of one, so
            multiplying a loss by them does not change the result.
    """

    batch: Batch
    indices: np.ndarray
    weights: torch.Tensor

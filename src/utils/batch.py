"""Transition-batch type shared by replay storage and agent updates."""

from typing import NamedTuple

import torch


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

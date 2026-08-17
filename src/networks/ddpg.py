"""Deep Deterministic Policy Gradient actor network."""

from itertools import pairwise

import torch
from torch import nn

from .actor_interface import IDetermActor
from .common import get_activation_builder


class DDActorNetwork(nn.Module, IDetermActor):
    """Deep Deterministic policy estimating mu(s) to maximise Q for contineous-control agents."""
    
    def __init__(
        self, 
        obs_dim: int,
        action_dim: int,
        hidden_dims: list[int],
        activation: str = "relu",
    ) -> None:
        """Deterministic policy whose samples are squashed into ``[-1, 1]``."""
        super().__init__()
        
        if obs_dim <= 0:
            raise ValueError("obs_dim must be positive.")
        if action_dim <= 0:
            raise ValueError("action_dim must be positive.")
        if not hidden_dims:
            raise ValueError("must specify at least one hidden layer.")
        if any(width <= 0 for width in hidden_dims):
            raise ValueError("hidden-layer widths must be positive.")
        
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_dims = tuple(hidden_dims)
        self.activation_name = activation.lower()
       
        activation_builder = get_activation_builder(self.activation_name)
        dimensions = [obs_dim, *self.hidden_dims]
        layers: list[nn.Module] = []
        
        for input_width, output_width in pairwise(dimensions):
            layers.extend((nn.Linear(input_width, output_width), activation_builder()))
        
        # always use tanh to reduce final output per action dimension to [-1, 1]
        # this can typically be scaled appropriatly to the bounds for the
        # respective contineous action space.
        layers.append(nn.Linear(dimensions[-1], action_dim))
        layers.append(nn.Tanh())
        
        self.network = nn.Sequential(*layers)
    
    def forward(
        self,
        obs: torch.Tensor
    ) -> torch.Tensor:
        # mu(s)
        return self.network(obs)
        
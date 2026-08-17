"""Shared neural-network components for continuous-control agents."""

from collections.abc import Callable
from itertools import pairwise

import torch
from torch import nn

# Map configuration-friendly names to uninstantiated PyTorch activation classes.
# Keeping the classes uninstantiated allows every hidden layer to receive its
# own activation module.
_ACTIVATIONS: dict[str, Callable[[], nn.Module]] = {
    "relu": nn.ReLU, # non-smooth, unbounded
    "silu": nn.SiLU, # smooth, unbounded
    "hardtanh": nn.Hardtanh, # non-smooth, bounded
    "tanh": nn.Tanh, # smooth, bounded
}


def get_activation_builder(name: str) -> Callable[[], nn.Module]:
    """Return a constructor for a registered activation function.

    Args:
        name: Case-insensitive activation name.

    Raises:
        ValueError: If the activation name is not registered.
    """
    # Convert the supplied name to lower case so values such as "ReLU" and
    # "relu" resolve to the same activation function.
    key = name.lower()

    # Reject unknown names early so configuration mistakes produce a clear
    # error instead of failing later during network construction.
    if key not in _ACTIVATIONS:
        options = ", ".join(_ACTIVATIONS)
        raise ValueError(f"Invalid activation '{name}'. Options: {options}")

    # Return the uninstantiated activation class. The caller can then create a
    # fresh activation instance for every hidden layer.
    return _ACTIVATIONS[key]

def polyak_update(target_net: nn.Module, online_net: nn.Module, tau: float) -> None:
    """Apply θ_target ← (1 - τ)θ_target + τθ_online.

    target_net (θ_target): frozen network read by `compute_td_target`;
        nudged toward `online_net` each call, never trained by backprop.
    online_net (θ_online): the live, gradient-trained network being tracked.
    tau (τ): smoothing coefficient — how much of `online_net` blends in
        per call.
    """
    if not 0.0 <= tau <= 1.0:
        raise ValueError("tau must be between 0 and 1.")

    with torch.no_grad():
        for target_param, online_param in zip(
            target_net.parameters(), online_net.parameters(), strict=True
        ):
            target_param.lerp_(online_param, tau)

class QNetwork(nn.Module):
    """MLP critic estimating Q(s, a) for continuous-control agents.

    The observation and action tensors are concatenated along their final
    dimension and passed through configurable nonlinear hidden layers.

    Args:
        obs_dim: Number of flattened observation features.
        action_dim: Number of continuous action features.
        hidden_dims: Positive widths of the hidden layers.
        activation: Registered activation name used after each hidden layer.

    Input shapes:
        obs: ``(..., obs_dim)``.
        action: ``(..., action_dim)``.

    Output shape:
        ``(..., 1)``.

    Optimiser ownership and device placement are intentionally left to the
    calling agent.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dims: list[int],
        activation: str = "relu",
    ) -> None:
        """Build the critic MLP after validating all feature dimensions."""
        super().__init__()

        # Validate the architecture before constructing any PyTorch layers.
        if obs_dim <= 0:
            raise ValueError("obs_dim must be positive.")
        if action_dim <= 0:
            raise ValueError("action_dim must be positive.")
        if not hidden_dims:
            raise ValueError("Must specify at least one hidden layer.")
        if any(width <= 0 for width in hidden_dims):
            raise ValueError("Hidden-layer widths must be positive.")

        # Retain an immutable description of the network architecture.
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_dims = tuple(hidden_dims)
        self.activation_name = activation.lower()

        # Fetch the selected activation class, such as nn.ReLU or nn.GELU.
        activation_builder = get_activation_builder(self.activation_name)

        # A critic evaluates Q(s, a), so its input contains both the flattened
        # observation features and the continuous action features.
        input_dim = obs_dim + action_dim

        # For example, hidden_dims=[256, 256] produces the dimension sequence:
        # (obs_dim + action_dim) -> 256 -> 256.
        dimensions = [input_dim, *self.hidden_dims]

        # Dynamically construct each hidden linear layer.
        layers: list[nn.Module] = []
        for input_width, output_width in pairwise(dimensions):
            layers.append(nn.Linear(input_width, output_width))

            # Introduce nonlinearity by creating a fresh instance of the
            # selected activation function after every hidden linear layer.
            layers.append(activation_builder())

        # Produce one scalar Q-value for each observation-action pair.
        # No activation is applied here because Q-values are unbounded.
        layers.append(nn.Linear(dimensions[-1], 1))

        # Register the ordered layers as a single PyTorch module
        # Applies each layer in order and ensures all parameters are tracked.
        self.network = nn.Sequential(*layers)

    def forward(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
    ) -> torch.Tensor:
        """Return Q-values for observation-action pairs."""
        # Concatenate observations and actions along the final feature
        # dimension whilst preserving any leading batch dimensions.
        features = torch.cat((obs, action), dim=-1)

        # Pass the combined features through the dynamically constructed MLP.
        return self.network(features)

from copy import deepcopy
from pathlib import Path

import torch
import torch.optim as optim
import numpy as np
import gymnasium as gym
import yaml

from src.networks.common import QNetwork
from src.networks.sac import ActorNetwork
from src.envs.factory import make_env
from src.utils.seeding import derive_component_seeds, seed_global_generators, DEFAULT_RUN_SEED

# Smoke test env
pendulum = make_env('Pendulum-v1', DEFAULT_RUN_SEED[0], g=9.81)

# Actual env
halfCheetah = make_env('HalfCheetah-v5', DEFAULT_RUN_SEED[0])


# Instantiate the twin online critic networks
q1 = QNetwork(pendulum.observation_space.shape[0], pendulum.action_space[])
q2 = QNetwork()

# Target critic networks are deep copies of the twin online critic networks
target_q1 = deepcopy(q1)
target_q2 = deepcopy(q2)

# Initially freeze target critic network parameters
target_q1.requires_grad_(False)
target_q2.requires_grad_(False)

def get_space_dim(space: gym.spaces.Space) -> int:
    """Helper to cleanly parse vector dimensions from a Gymnasium space."""
    if isinstance(space, gym.spaces.Box):
        return int(np.prod(space.shape))
    raise ValueError(f"Unsupported space type: {type(space)}")


def main():
    # Load hyperparameter configuration
    config_path = Path("configs/sac.yaml")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # Initialise environment dynamically
    env = gym.make(config["env_id"])

    # Derive dimensions directly from the environment spaces
    obs_dim = get_space_dim(env.observation_space)
    action_dim = get_space_dim(env.action_space)

    # Instantiate Q-networks cleanly using config values + env dimensions
    model_cfg = config["model"]

    q1 = QNetwork(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_dims=model_cfg["hidden_dims"],
        activation=model_cfg["activation"],
    )

    q2 = QNetwork(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_dims=model_cfg["hidden_dims"],
        activation=model_cfg["activation"],
    )

    # Move to GPU/CPU based on config & availability
    device = torch.device(
        "cuda" if config.get("cuda") and torch.cuda.is_available() else "cpu"
    )
    q1.to(device)
    q2.to(device)

    # Setup optimiser
    lr = config["optimiser"]["lr"]
    q_optimiser = optim.Adam(
        list(q1.parameters()) + list(q2.parameters()), lr=lr
    )

    print(
        f"Initialised SAC Q-Networks for '{config['env_id']}' "
        f"(obs_dim={obs_dim}, action_dim={action_dim}) on device '{device}'."
    )


if __name__ == "__main__":
    main()
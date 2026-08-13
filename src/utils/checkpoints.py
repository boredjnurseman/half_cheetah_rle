"""Serialise and reconstruct evaluation-only SAC policy checkpoints."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import ArrayLike

from src.agents.sac_agent import SACAgent
from src.networks.sac import ActorNetwork
from src.utils.config import TrainingConfig


@dataclass(frozen=True)
class LoadedPolicy:
    """Reconstructed actor and metadata required for deterministic rollouts."""

    actor: ActorNetwork
    env_id: str
    env_kwargs: dict[str, Any]
    action_low: np.ndarray
    action_high: np.ndarray
    step: int
    mean_return: float
    device: torch.device

    def select_action(self, observation: ArrayLike) -> np.ndarray:
        """Return the deterministic normalised action for one observation."""
        observation_tensor = torch.as_tensor(
            observation,
            dtype=torch.float32,
            device=self.device,
        ).reshape(1, -1)
        with torch.no_grad():
            mean, _ = self.actor(observation_tensor)
            action = torch.tanh(mean)
        return action.squeeze(0).cpu().numpy()


def milestone_checkpoint_path(directory: str | Path, step: int) -> Path:
    """Return a zero-padded milestone checkpoint path."""
    if step < 0:
        raise ValueError("step must be non-negative")
    return Path(directory) / f"step-{step:06d}.pt"


def save_policy_checkpoint(
    path: str | Path,
    agent: SACAgent,
    config: TrainingConfig,
    action_low: ArrayLike,
    action_high: ArrayLike,
    step: int,
    mean_return: float,
) -> None:
    """Save one actor and its evaluation metadata, excluding training state."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    # Tensor bounds keep the checkpoint compatible with PyTorch's restricted
    # weights-only loader instead of requiring arbitrary NumPy reconstruction.
    payload = {
        "format_version": 1,
        "actor_state_dict": agent.actor.state_dict(),
        "obs_dim": agent.actor.obs_dim,
        "action_dim": agent.actor.action_dim,
        "hidden_dims": list(agent.actor.hidden_dims),
        "activation": agent.actor.activation_name,
        "env_id": config.env_id,
        "env_kwargs": config.env_kwargs,
        "action_low": torch.as_tensor(action_low, dtype=torch.float32),
        "action_high": torch.as_tensor(action_high, dtype=torch.float32),
        "step": int(step),
        "mean_return": float(mean_return),
    }
    torch.save(payload, destination)


def load_policy_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
) -> LoadedPolicy:
    """Load a versioned evaluation checkpoint on the requested device."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {source}")

    target_device = torch.device(device)
    payload = torch.load(source, map_location=target_device, weights_only=True)
    if payload.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format")

    try:
        actor = ActorNetwork(
            int(payload["obs_dim"]),
            int(payload["action_dim"]),
            [int(width) for width in payload["hidden_dims"]],
            activation=str(payload["activation"]),
        ).to(target_device)
        actor.load_state_dict(payload["actor_state_dict"])
        actor.eval()
        return LoadedPolicy(
            actor=actor,
            env_id=str(payload["env_id"]),
            env_kwargs=dict(payload["env_kwargs"]),
            action_low=payload["action_low"].cpu().numpy(),
            action_high=payload["action_high"].cpu().numpy(),
            step=int(payload["step"]),
            mean_return=float(payload["mean_return"]),
            device=target_device,
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid checkpoint metadata: {error}") from error


def should_replace_best(candidate_return: float, best_return: float) -> bool:
    """Return whether a candidate strictly improves the selected policy."""
    return candidate_return > best_return

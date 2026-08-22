"""Atomic PyTorch checkpoint saving and loading manager and evaluation policy serialisation.

Checkpoints are tagged with an ``algorithm`` field so a shared save/load
pipeline can serve multiple actor-critic implementations.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from numpy.typing import ArrayLike

from src.networks.actor_interface import IActor, IDetermActor, ISoftActor
from src.networks.sac import SACActorNetwork
from src.networks.td3 import TD3ActorNetwork
from src.utils.training_config import TrainingConfig


class CheckpointManager:
    """Manager for fault-tolerant, atomic PyTorch model checkpointing.

    Saves and loads agent model weights, optimizer states, training steps, and
    metadata. Uses atomic file replacement to protect against file corruption
    during abrupt runtime interruptions (e.g. Google Colab timeouts).

    Attributes:
        checkpoint_dir: Directory where checkpoint files are saved.
    """

    def __init__(self, checkpoint_dir: str | Path) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(
        self,
        filename: str,
        step: int,
        agent_state: dict[str, Any],
        metadata: dict[str, Any] | None = None,
        is_best: bool = False,
    ) -> Path:
        """Atomically save training state to disk.

        Args:
            filename: Target checkpoint filename (e.g., ``step_100000.pt``).
            step: Current training environment step.
            agent_state: Dictionary containing model and optimizer state_dicts.
            metadata: Optional dictionary with hyperparameter or seed details.
            is_best: If True, also updates ``best_model.pt``.

        Returns:
            Path to the saved checkpoint file.
        """
        target_path = self.checkpoint_dir / filename
        temp_path = self.checkpoint_dir / f"{filename}.tmp"

        payload = {
            "step": step,
            "agent_state": agent_state,
            "metadata": metadata or {},
        }

        # Write to temporary file first, then perform atomic rename
        torch.save(payload, temp_path)
        os.replace(temp_path, target_path)

        if is_best:
            best_path = self.checkpoint_dir / "best_model.pt"
            torch.save(payload, temp_path)
            os.replace(temp_path, best_path)

        return target_path

    def load_checkpoint(
        self,
        filepath: str | Path,
        map_location: str | torch.device = "cpu",
    ) -> dict[str, Any]:
        """Load a checkpoint payload from disk.

        Args:
            filepath: Path to the ``.pt`` checkpoint file.
            map_location: PyTorch device mapping (defaults to CPU).

        Returns:
            Checkpoint dictionary containing step, agent_state, and metadata.
        """
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint file not found: {path}")

        return torch.load(path, map_location=map_location, weights_only=False)

    def find_latest_checkpoint(self) -> Path | None:
        """Find the most recent checkpoint file in the directory based on step number."""
        checkpoints = list(self.checkpoint_dir.glob("step_*.pt"))
        if not checkpoints:
            return None

        def extract_step(path: Path) -> int:
            try:
                # Expect filenames like step_100000.pt
                return int(path.stem.split("_")[1])
            except (IndexError, ValueError):
                return -1

        checkpoints.sort(key=extract_step)
        return checkpoints[-1] if checkpoints else None


class ActorModule(Protocol):
    """Structural contract for an algorithm's actor network."""

    obs_dim: int
    action_dim: int
    hidden_dims: tuple[int, ...]
    activation_name: str

    def state_dict(self) -> dict[str, Any]: ...


class HasActor(Protocol):
    """Structural contract for `save_policy_checkpoint`'s ``agent`` parameter."""

    actor: ActorModule


@dataclass(frozen=True)
class LoadedPolicy:
    """Reconstructed actor and metadata required for deterministic rollouts."""

    actor: IActor
    algorithm: str
    env_id: str
    env_kwargs: dict[str, Any]
    action_low: np.ndarray
    action_high: np.ndarray
    step: int
    mean_return: float
    device: torch.device

    def select_action(self, obs: ArrayLike) -> np.ndarray:
        """Return the actor's deterministic normalised action for one observation."""
        obs_tensor = torch.as_tensor(
            obs, dtype=torch.float32, device=self.device
        ).reshape(1, -1)
        with torch.no_grad():
            if isinstance(self.actor, ISoftActor):
                mean, _ = self.actor(obs_tensor)
                action = torch.tanh(mean)
            elif isinstance(self.actor, IDetermActor):
                mean = self.actor(obs_tensor)
                
                # already normalised output
                action = mean 
            else:
                raise TypeError(f"unsupported actor type: {type(self.actor)}")
            
        return action.squeeze(0).cpu().numpy()


def milestone_checkpoint_path(directory: str | Path, step: int) -> Path:
    """Return a zero-padded milestone checkpoint path."""
    if step < 0:
        raise ValueError("step must be non-negative")
    return Path(directory) / f"step-{step:06d}.pt"


def save_policy_checkpoint(
    path: str | Path,
    agent: HasActor,
    config: TrainingConfig,
    action_low: ArrayLike,
    action_high: ArrayLike,
    step: int,
    mean_return: float,
    algorithm: str = "sac",
) -> None:
    """Save the selected actor and evaluation metadata, excluding training state."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "format_version": 1,
        "algorithm": algorithm,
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
        algorithm = str(payload["algorithm"])

        if algorithm == "sac":
            actor = SACActorNetwork(
                int(payload["obs_dim"]),
                int(payload["action_dim"]),
                [int(width) for width in payload["hidden_dims"]],
                activation=str(payload["activation"]),
            ).to(target_device)
            actor.load_state_dict(payload["actor_state_dict"])
        elif algorithm == "td3":
            actor = TD3ActorNetwork(
                int(payload["obs_dim"]),
                int(payload["action_dim"]),
                [int(width) for width in payload["hidden_dims"]],
                activation=str(payload["activation"]),
            ).to(target_device)
            actor.load_state_dict(payload["actor_state_dict"])
        else:
            raise ValueError(f"Unknown checkpoint algorithm: {algorithm!r}")

        actor.eval()
        return LoadedPolicy(
            actor=actor,
            algorithm=algorithm,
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

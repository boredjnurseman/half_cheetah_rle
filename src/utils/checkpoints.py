"""Atomic PyTorch checkpoint saving and loading manager."""

import os
from pathlib import Path
from typing import Any

import torch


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

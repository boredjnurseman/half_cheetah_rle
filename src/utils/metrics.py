"""Metric logging utility for TensorBoard monitoring and CSV export."""

import csv
import os
from pathlib import Path
from typing import Any

import numpy as np
from torch.utils.tensorboard import SummaryWriter


class MetricLogger:
    """Production-grade experiment logger wrapping TensorBoard and CSV logging.

    Attributes:
        log_dir: Directory where TensorBoard events and CSV summaries are written.
        writer: PyTorch SummaryWriter instance.
        csv_path: Path to the detailed evaluation metrics CSV file.
    """

    def __init__(self, log_dir: str | Path, run_name: str = "experiment") -> None:
        self.log_dir = Path(log_dir) / run_name
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.tb_dir = self.log_dir / "tensorboard"
        self.writer = SummaryWriter(log_dir=str(self.tb_dir))

        self.csv_path = self.log_dir / "eval_metrics.csv"
        self._init_csv()

    def _init_csv(self) -> None:
        """Initialize the CSV metrics file with headers if it does not exist."""
        if not self.csv_path.exists():
            headers = [
                "step",
                "mean_return",
                "std_return",
                "mean_forward_return",
                "mean_ctrl_return",
                "mean_velocity",
                "pitch_std",
                "mean_episode_length",
            ]
            with open(self.csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(headers)

    def log_training_step(
        self,
        step: int,
        actor_loss: float | None = None,
        critic_loss: float | None = None,
        q_value: float | None = None,
        alpha: float | None = None,
    ) -> None:
        """Log training step scalar metrics to TensorBoard."""
        if critic_loss is not None:
            self.writer.add_scalar("Train/Critic_Loss", critic_loss, step)
        if actor_loss is not None:
            self.writer.add_scalar("Train/Actor_Loss", actor_loss, step)
        if q_value is not None:
            self.writer.add_scalar("Train/Mean_Q_Value", q_value, step)
        if alpha is not None:
            self.writer.add_scalar("Train/Alpha_Entropy", alpha, step)

    def log_evaluation(
        self,
        step: int,
        eval_metrics: list[dict[str, Any]],
    ) -> dict[str, float]:
        """Aggregate evaluation metrics over episodes, log to TB, and write CSV.

        Args:
            step: Current global environment training step.
            eval_metrics: List of episode metrics dictionaries produced by
                ``RewardDecompositionWrapper``.

        Returns:
            Dictionary containing aggregated summary statistics (mean & std).
        """
        if not eval_metrics:
            return {}

        returns = [m["return"] for m in eval_metrics]
        forward_returns = [m["forward_return"] for m in eval_metrics]
        ctrl_returns = [m["ctrl_return"] for m in eval_metrics]
        velocities = [m["mean_velocity"] for m in eval_metrics]
        pitch_stds = [m["pitch_std"] for m in eval_metrics]
        lengths = [m["length"] for m in eval_metrics]

        summary = {
            "mean_return": float(np.mean(returns)),
            "std_return": float(np.std(returns)),
            "mean_forward_return": float(np.mean(forward_returns)),
            "mean_ctrl_return": float(np.mean(ctrl_returns)),
            "mean_velocity": float(np.mean(velocities)),
            "pitch_std": float(np.mean(pitch_stds)),
            "mean_episode_length": float(np.mean(lengths)),
        }

        # Log aggregated evaluation metrics to TensorBoard under clean channel hierarchies
        self.writer.add_scalar("Eval/Mean_Return", summary["mean_return"], step)
        self.writer.add_scalar("Eval/Std_Return", summary["std_return"], step)
        self.writer.add_scalar("Return/Forward_Reward", summary["mean_forward_return"], step)
        self.writer.add_scalar("Return/Control_Penalty", summary["mean_ctrl_return"], step)
        self.writer.add_scalar("Metrics/Average_Velocity_ms", summary["mean_velocity"], step)
        self.writer.add_scalar("Metrics/Pitch_Stability_Std", summary["pitch_std"], step)

        # Write row to CSV for offline plotting with pandas / matplotlib
        with open(self.csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                step,
                summary["mean_return"],
                summary["std_return"],
                summary["mean_forward_return"],
                summary["mean_ctrl_return"],
                summary["mean_velocity"],
                summary["pitch_std"],
                summary["mean_episode_length"],
            ])

        self.writer.flush()
        return summary

    def close(self) -> None:
        """Close the PyTorch SummaryWriter."""
        self.writer.close()
